"""Physics-based radar sensing model (replaces the synthetic 'error scale' with a radar SNR).

A monostatic ISAC radar at the BS measures each path's two-way delay, two-way Doppler and
angle. Its errors follow from the radar itself instead of being set by hand:
  * estimation noise at the Cramer-Rao bound for a flat-spectrum waveform:
      sigma_tau = sqrt(3) / (pi * B * sqrt(2 rho))        (two-way delay, B = radar bandwidth)
      sigma_fD  = sqrt(3) / (pi * T * sqrt(2 rho))        (two-way Doppler, T = CPI)
      sigma_u   = sqrt(6 / (N (N^2 - 1))) / (pi * sqrt(rho))   (u = sin(angle), N-element ULA)
    one-way delay/Doppler errors are half the two-way ones;
  * detection (Swerling I): P_d = Pfa ** (1 / (1 + rho));
  * resolution: two detected paths inside one delay x Doppler x angle cell (1/B, 1/T, 2/N)
    merge into one estimate at their power-weighted mean (a biased, missed path);
  * false alarms: Poisson clutter peaks, mean `false_rate` per slot.
rho = per-path integrated radar SNR = radar_snr (of the whole channel) x path power share.
The radar's reported uncertainty is computed from its own CRB at its *estimated* SNR
(+-1 dB), expressed in the same units as the synthetic error scale (30 ns, 15 Hz, 2 deg = 1),
so models trained on the synthetic scale can consume it. It cannot see merges: that is
the realistic gap between reported and actual quality.
"""
import math
import torch

PRESETS = {
    # wideband ISAC radar: 100 MHz, 10 ms coherent processing interval
    "wide":   dict(bw=100e6, cpi=10e-3, false_rate=0.2, pfa=1e-4),
    # radar restricted to the uplink's own band and slot: 72 x 30 kHz, one 0.5 ms slot
    "inband": dict(bw=72 * 30e3, cpi=14 * 1.07 / 30e3, false_rate=0.2, pfa=1e-4),
    # moderate: 20 MHz, 2 ms
    "mid":    dict(bw=20e6, cpi=2e-3, false_rate=0.2, pfa=1e-4),
}


def sense_radar(cfg, p, radar_snr_db, preset="wide", gen=None):
    pr = PRESETS[preset]
    B, L = p["delay"].shape
    S = cfg.max_sensed
    dev = p["delay"].device
    N = cfg.n_rx
    rnd = lambda *sh: torch.randn(*sh, generator=gen, device=dev)
    uni = lambda *sh: torch.rand(*sh, generator=gen, device=dev)

    power = (p["gain"].abs() ** 2) * p["mask"]
    rho = (10 ** (radar_snr_db / 10))[:, None] * power / power.sum(1, keepdim=True).clamp(min=1e-12)
    rho = rho.clamp(min=1e-6)

    s_tau = math.sqrt(3) / (math.pi * pr["bw"] * torch.sqrt(2 * rho)) / 2          # one-way [s]
    s_fd = math.sqrt(3) / (math.pi * pr["cpi"] * torch.sqrt(2 * rho)) / 2          # one-way [Hz]
    s_u = math.sqrt(6 / (N * (N * N - 1))) / (math.pi * torch.sqrt(rho))
    u = torch.sin(p["aoa"])
    d = (p["delay"] + rnd(B, L) * s_tau).clamp(min=0)
    f = p["doppler"] + rnd(B, L) * s_fd
    uu = (u + rnd(B, L) * s_u).clamp(-0.999, 0.999)

    pd = pr["pfa"] ** (1 / (1 + rho))
    det = p["mask"] & (uni(B, L) < pd)

    # resolution merging, strongest first
    cell_t, cell_f, cell_u = 1 / pr["bw"] / 2, 1 / pr["cpi"] / 2, 2 / N            # one-way cells
    order = torch.argsort(power, dim=1, descending=True)
    for ii in range(L):
        for jj in range(ii + 1, L):
            i, j = order[:, ii], order[:, jj]
            g = lambda x, k: x.gather(1, k[:, None]).squeeze(1)
            close = (g(det, i) & g(det, j)
                     & ((g(p["delay"], i) - g(p["delay"], j)).abs() < cell_t)
                     & ((g(p["doppler"], i) - g(p["doppler"], j)).abs() < cell_f)
                     & ((g(u, i) - g(u, j)).abs() < cell_u))
            if close.any():
                wi, wj = g(power, i), g(power, j)
                w = wi / (wi + wj)
                for x in (d, f, uu):
                    new = w * g(x, i) + (1 - w) * g(x, j)
                    x.scatter_(1, i[:, None], torch.where(close, new, g(x, i))[:, None])
                det.scatter_(1, j[:, None], (g(det, j) & ~close)[:, None])

    out = {k: torch.zeros(B, S, device=dev) for k in ("delay", "doppler", "aoa")}
    out["mask"] = torch.zeros(B, S, dtype=torch.bool, device=dev)
    out["delay"][:, :L], out["doppler"][:, :L], out["aoa"][:, :L] = d, f, torch.asin(uu)
    out["mask"][:, :L] = det
    # false alarms (at most S - L)
    nf = torch.poisson(torch.full((B,), pr["false_rate"], device=dev), generator=gen).long().clamp(max=S - L)
    fd_max = p["doppler"].abs().amax(1).clamp(min=1.0)
    for k in range(S - L):
        on = nf > k
        out["delay"][:, L + k] = uni(B) * cfg.max_delay
        out["doppler"][:, L + k] = (uni(B) * 2 - 1) * fd_max
        out["aoa"][:, L + k] = (uni(B) * 2 - 1) * math.radians(cfg.max_aoa_deg)
        out["mask"][:, L + k] = on

    # reported uncertainty: CRB at the radar's own (+-1 dB) SNR estimate, in synthetic-scale units
    rho_hat = rho * torch.exp(0.23 * rnd(B, L))
    nu = torch.sqrt(((s_tau * torch.sqrt(rho / rho_hat) / cfg.sens_sigma_delay) ** 2
                     + (s_fd * torch.sqrt(rho / rho_hat) / cfg.sens_sigma_doppler) ** 2
                     + (torch.rad2deg(s_u * torch.sqrt(rho / rho_hat)) / cfg.sens_sigma_aoa_deg) ** 2) / 3)
    wdet = power * det
    rep = torch.sqrt((wdet * nu ** 2).sum(1) / wdet.sum(1).clamp(min=1e-12))
    rep = torch.where(det.any(1), rep, torch.full_like(rep, 10.0))               # nothing detected
    out["reported"] = rep
    # diagnostics: true per-slot error in the same units (for plots, never fed to receivers)
    e = torch.sqrt((((d - p["delay"]) / cfg.sens_sigma_delay) ** 2
                    + ((f - p["doppler"]) / cfg.sens_sigma_doppler) ** 2
                    + (torch.rad2deg(torch.asin(uu) - p["aoa"]) / cfg.sens_sigma_aoa_deg) ** 2) / 3)
    out["true_err"] = torch.sqrt((wdet * e ** 2).sum(1) / wdet.sum(1).clamp(min=1e-12))
    out["n_missed"] = (p["mask"] & ~det).sum(1)
    return out
