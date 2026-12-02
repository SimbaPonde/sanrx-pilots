"""Geometric street scene and bistatic sensing-to-uplink mapping (stage 2).

Scene (2-D, BS at the origin, ULA broadside along +x):
  * the user (UE) at 50-250 m, azimuth within +-50 deg, moving with a random heading;
  * 1-5 point scatterers (buildings, cars) at 30-300 m, azimuth within +-60 deg;
  * uplink paths: line of sight (blocked with probability p_block) and single-bounce paths
    UE -> scatterer -> BS; each scatterer is n_sub facets spread by ~2 m, so the channel has
    small clusters while a radar resolves only their centres. Each path's delay, Doppler and BS angle follow
    from the geometry, so the channel and the radar see the same world.

Bistatic mapping. A monostatic radar at the BS does NOT measure the uplink paths. It measures
objects: the UE (range, angle, radial velocity) and each scatterer (range, angle, ~0 velocity).
The uplink path parameters are then computed from those object estimates:
    delay_s   = (|ue - s| + |s|) / c - |ue| / c          (excess delay, relative to LoS)
    doppler_s = v_ue . unit(s - ue) / lambda
    angle_s   = angle of s seen from the BS
which needs the UE's position AND its full velocity vector. The radar measures only the radial
velocity; the tangential part comes from tracking, with error sigma_tan (default 3 m/s).
Errors in UE range/angle therefore spread into EVERY scattered path, and if the UE is not
detected (blocked LoS or missed) no path can be mapped at all.

The reported uncertainty is propagated through the same geometry by sampling: the radar's
CRB-level errors are redrawn n_mc times, the mapping recomputed, and the spread of the mapped
parameters (in synthetic-scale units) is reported.
"""
import math

import torch

from .radar import PRESETS

C = 3e8


def sample_scene(cfg, batch, speed_kmh, gen=None, p_block=0.2, max_scat=None, n_sub=4, spread_m=2.0):
    dev = speed_kmh.device
    L = cfg.max_paths                       # path 0 = LoS, paths 1.. = scatterers
    S = L - 1 if max_scat is None else max_scat
    uni = lambda *sh: torch.rand(*sh, generator=gen, device=dev)

    r_ue = 50 + 200 * uni(batch)
    a_ue = torch.deg2rad((uni(batch) * 2 - 1) * 50)
    ue = torch.stack([r_ue * torch.cos(a_ue), r_ue * torch.sin(a_ue)], -1)          # [B,2]
    head = uni(batch) * 2 * math.pi
    vel = (speed_kmh / 3.6)[:, None] * torch.stack([torch.cos(head), torch.sin(head)], -1)

    r_s = 30 + 270 * uni(batch, S)
    a_s = torch.deg2rad((uni(batch, S) * 2 - 1) * 60)
    sc = torch.stack([r_s * torch.cos(a_s), r_s * torch.sin(a_s)], -1)              # [B,S,2]
    n_s = torch.randint(1, S + 1, (batch,), generator=gen, device=dev)
    s_on = torch.arange(S, device=dev)[None] < n_s[:, None]
    rcs = torch.exp(0.8 * torch.randn(batch, S, generator=gen, device=dev)) * 3.0   # scatterer strength
    los_on = uni(batch) > p_block

    p = path_params(cfg, ue, vel, sc)
    d1 = (sc - ue[:, None]).norm(dim=-1)
    pw = torch.cat([(1 / r_ue ** 2)[:, None], rcs / (d1 * r_s) ** 2 * 0.05], 1)     # LoS, bounce
    mask = torch.cat([los_on[:, None], s_on], 1) & (p["delay"] <= cfg.max_delay)
    # when LoS is blocked, delays are relative to the first scattered arrival
    ref = torch.where(mask, p["delay"], torch.full_like(p["delay"], 1e9)).amin(1, keepdim=True)
    ref = torch.where(los_on[:, None], torch.zeros_like(ref), ref.clamp(max=1.0))
    pw = pw * mask
    pw = pw / pw.sum(1, keepdim=True).clamp(min=1e-30)
    # what a radar can resolve: one path per object (LoS + scatterer centres)
    centres = dict(delay=(p["delay"] - ref).clamp(min=0), doppler=p["doppler"], aoa=p["aoa"],
                   gain=torch.sqrt(pw).to(torch.complex64), mask=mask)
    # the channel: each scatterer is n_sub facets spread by ~spread_m (diffuse-ish clusters)
    sub = sc[:, :, None, :] + spread_m * torch.randn(batch, S, n_sub, 2, generator=gen, device=dev)
    q = path_params(cfg, ue, vel, sub.reshape(batch, S * n_sub, 2))
    sub_pw = (pw[:, 1:, None] / n_sub).expand(batch, S, n_sub).reshape(batch, -1)
    sub_on = mask[:, 1:, None].expand(batch, S, n_sub).reshape(batch, -1)
    delay = torch.cat([p["delay"][:, :1], q["delay"][:, 1:]], 1)
    rays = dict(delay=(delay - ref).clamp(min=0), doppler=torch.cat([p["doppler"][:, :1], q["doppler"][:, 1:]], 1),
                aoa=torch.cat([p["aoa"][:, :1], q["aoa"][:, 1:]], 1),
                mask=torch.cat([mask[:, :1], sub_on], 1))
    rpw = torch.cat([pw[:, :1], sub_pw], 1) * rays["mask"]
    phase = uni(batch, rpw.shape[1]) * 2 * math.pi
    rays["gain"] = (torch.sqrt(rpw) * torch.exp(1j * phase)).to(torch.complex64)
    geo = dict(ue=ue, vel=vel, sc=sc, s_on=s_on, rcs=rcs, los_on=los_on, centres=centres)
    return rays, centres, geo


def path_params(cfg, ue, vel, sc):
    """Uplink path parameters from geometry. ue [...,2], vel [...,2], sc [...,S,2] ->
    delay (excess over LoS), doppler, aoa: [..., 1+S]."""
    r_ue = ue.norm(dim=-1)
    d1 = (sc - ue[..., None, :]).norm(dim=-1)
    r_s = sc.norm(dim=-1)
    delay = torch.cat([torch.zeros_like(r_ue)[..., None], (d1 + r_s - r_ue[..., None]) / C], -1)
    u_los = -ue / r_ue[..., None]                                                  # UE -> BS
    u_s = (sc - ue[..., None, :]) / d1[..., None]                                  # UE -> scatterer
    dop = torch.cat([(vel * u_los).sum(-1)[..., None], (vel[..., None, :] * u_s).sum(-1)], -1) / cfg.wavelength
    aoa = torch.cat([torch.atan2(ue[..., 1], ue[..., 0])[..., None], torch.atan2(sc[..., 1], sc[..., 0])], -1)
    return dict(delay=delay, doppler=dop, aoa=aoa)


def _radar_measure(cfg, pos, vel_r, rho, pr, n, gen):
    """Noisy (range, angle, radial velocity) of objects at pos [B,O,2]; n extra draws -> [n+1,B,O]."""
    dev = pos.device
    B, O = pos.shape[:2]
    N = cfg.n_rx
    s_tau2 = math.sqrt(3) / (math.pi * pr["bw"] * torch.sqrt(2 * rho))            # two-way delay
    s_r = C * s_tau2 / 2
    s_fd2 = math.sqrt(3) / (math.pi * pr["cpi"] * torch.sqrt(2 * rho))
    s_v = cfg.wavelength * s_fd2 / 2
    s_u = math.sqrt(6 / (N * (N * N - 1))) / (math.pi * torch.sqrt(rho))
    rnd = lambda: torch.randn(n + 1, B, O, generator=gen, device=dev)
    r = pos.norm(dim=-1)
    u = torch.sin(torch.atan2(pos[..., 1], pos[..., 0]))
    r_h = r + rnd() * s_r
    u_h = (u + rnd() * s_u).clamp(-0.999, 0.999)
    v_h = vel_r + rnd() * s_v
    a_h = torch.asin(u_h)
    p_h = torch.stack([r_h * torch.cos(a_h), r_h * torch.sin(a_h)], -1)           # [n+1,B,O,2]
    return p_h, v_h


def sense_bistatic(cfg, paths_unused, geo, radar_snr_db, preset="wide", gen=None, sigma_tan=3.0, n_mc=8,
                   track=False, sigma_track_pos=1.5, sigma_track_vel=1.0):
    """track=True: when the radar does not see the UE (blocked LoS or missed), use a tracked
    position/velocity (e.g. from earlier slots or uplink positioning) with the given errors,
    so the scattered paths can still be mapped."""
    pr = PRESETS[preset]
    paths = geo["centres"]
    ue, vel, sc = geo["ue"], geo["vel"], geo["sc"]
    B, S = sc.shape[:2]
    L = 1 + S
    dev = ue.device
    snr = 10 ** (radar_snr_db / 10)
    # echo strength: radar_snr is the UE echo's SNR; scatterers scale with RCS / R^4
    r_ue, r_s = ue.norm(dim=-1), sc.norm(dim=-1)
    rho_ue = snr.clamp(min=1e-6)
    rho_s = (snr[:, None] * geo["rcs"] * (r_ue[:, None] / r_s) ** 4).clamp(min=1e-6)
    pfa = pr["pfa"]
    det_ue = geo["los_on"] & (torch.rand(B, generator=gen, device=dev) < pfa ** (1 / (1 + rho_ue)))
    det_s = geo["s_on"] & (torch.rand(B, S, generator=gen, device=dev) < pfa ** (1 / (1 + rho_s)))

    u_rad = ue / r_ue[:, None]
    v_rad = (vel * u_rad).sum(-1)
    ue_h, vr_h = _radar_measure(cfg, ue[:, None], v_rad[:, None], rho_ue[:, None], pr, n_mc, gen)
    sc_h, _ = _radar_measure(cfg, sc, torch.zeros(B, S, device=dev), rho_s, pr, n_mc, gen)
    ue_h, vr_h = ue_h[:, :, 0], vr_h[:, :, 0]                                       # [M,B,2], [M,B]
    # velocity: radial from the radar, tangential from tracking
    rh = ue_h.norm(dim=-1, keepdim=True)
    u_r = ue_h / rh
    u_t = torch.stack([-u_r[..., 1], u_r[..., 0]], -1)
    v_tan = (vel * torch.stack([-u_rad[:, 1], u_rad[:, 0]], -1)).sum(-1)
    v_t = v_tan + sigma_tan * torch.randn(n_mc + 1, B, generator=gen, device=dev)
    vel_h = vr_h[..., None] * u_r + v_t[..., None] * u_t
    if track:
        M = n_mc + 1
        trk_p = ue + sigma_track_pos * torch.randn(M, B, 2, generator=gen, device=dev)
        trk_v = vel + sigma_track_vel * torch.randn(M, B, 2, generator=gen, device=dev)
        use = ~det_ue[None, :, None]
        ue_h = torch.where(use, trk_p, ue_h)
        vel_h = torch.where(use, trk_v, vel_h)
    m = path_params(cfg, ue_h, vel_h, sc_h)                                          # [M,B,L]

    if track:
        # truth delays are relative to the first arrival when LoS is blocked: do the same
        d_all = m["delay"]
        msk = torch.cat([det_ue[:, None], det_s], 1)[None] & torch.cat([geo["los_on"][:, None], geo["s_on"]], 1)[None]
        first = torch.where(msk, d_all, torch.full_like(d_all, 1e9)).amin(-1, keepdim=True)
        first = torch.where(det_ue[None, :, None], torch.zeros_like(first), first.clamp(max=1.0))
        m["delay"] = (d_all - first).clamp(min=0)
    est = {k: v[0] for k, v in m.items()}                                            # the estimate
    spread = {k: v[1:].std(0) for k, v in m.items()}                                 # its uncertainty
    have_ue = det_ue | torch.full_like(det_ue, track)                                 # nothing without the UE
    mask = torch.cat([det_ue[:, None], det_s], 1) & have_ue[:, None]
    mask = mask & (est["delay"] <= cfg.max_delay) & paths["mask"].new_ones(B, L)
    mask = mask & torch.cat([geo["los_on"][:, None], geo["s_on"]], 1)

    Smax = cfg.max_sensed
    out = {k: torch.zeros(B, Smax, device=dev) for k in ("delay", "doppler", "aoa")}
    out["mask"] = torch.zeros(B, Smax, dtype=torch.bool, device=dev)
    out["delay"][:, :L] = est["delay"].clamp(min=0)
    out["doppler"][:, :L] = est["doppler"]
    out["aoa"][:, :L] = est["aoa"]
    out["mask"][:, :L] = mask

    nu = torch.sqrt(((spread["delay"] / cfg.sens_sigma_delay) ** 2
                     + (spread["doppler"] / cfg.sens_sigma_doppler) ** 2
                     + (torch.rad2deg(spread["aoa"]) / cfg.sens_sigma_aoa_deg) ** 2) / 3)
    w = (paths["gain"].abs() ** 2) * mask
    rep = torch.sqrt((w * nu ** 2).sum(1) / w.sum(1).clamp(min=1e-30))
    out["reported"] = torch.where(mask.any(1), rep, torch.full_like(rep, 10.0))
    e = torch.sqrt((((est["delay"] - paths["delay"]) / cfg.sens_sigma_delay) ** 2
                    + ((est["doppler"] - paths["doppler"]) / cfg.sens_sigma_doppler) ** 2
                    + (torch.rad2deg(est["aoa"] - paths["aoa"]) / cfg.sens_sigma_aoa_deg) ** 2) / 3)
    out["true_err"] = torch.sqrt((w * e ** 2).sum(1) / w.sum(1).clamp(min=1e-30))
    out["n_missed"] = (paths["mask"] & ~mask).sum(1)
    return out
