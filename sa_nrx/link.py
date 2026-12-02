"""Transmitter, AWGN, classical receivers and the sensing-parametric channel estimate."""
import math
import torch

from .config import SysConfig
from .channel import sample_paths, channel_from_paths, sense, path_basis

# ---------------------------------------------------------------- square Gray QAM (16 / 64)
def _gray_pam(m):
    """Gray-coded PAM levels for m bits per dimension: bit pattern (MSB first) -> level."""
    n = 2 ** m
    lv = torch.zeros(n)
    for i in range(n):                      # i = binary-reflected Gray index of position
        g = i ^ (i >> 1)
        lv[g] = 2 * i - (n - 1)
    return lv


def _qam_table(nb):
    m = nb // 2
    lv = _gray_pam(m)
    norm = math.sqrt(2 * (4 ** m - 1) / 3)  # unit average energy
    pts, bits = [], []
    for i in range(2 ** nb):
        b = [(i >> (nb - 1 - j)) & 1 for j in range(nb)]
        ri = int("".join(map(str, b[:m])), 2)
        qi = int("".join(map(str, b[m:])), 2)
        pts.append(complex(lv[ri], lv[qi]) / norm)
        bits.append(b)
    return torch.tensor(pts, dtype=torch.complex64), torch.tensor(bits, dtype=torch.float32)


_TABLES = {nb: _qam_table(nb) for nb in (2, 4, 6, 8)}
QAM_PTS, QAM_BITS = _TABLES[4]             # 16-QAM (kept for backward compatibility)


def qam_mod(bits):  # bits [..., nb] -> symbols [...]
    nb = bits.shape[-1]
    w = (2 ** torch.arange(nb - 1, -1, -1, device=bits.device)).float()
    idx = (bits * w).sum(-1).long()
    return _TABLES[nb][0].to(bits.device)[idx]


def qam_llr(x_hat, noise_var, nb=4):
    """Max-log bit logits (log P(b=1)/P(b=0)) for square Gray QAM with nb bits/symbol."""
    pts, bits = _TABLES[nb][0].to(x_hat.device), _TABLES[nb][1].to(x_hat.device)
    d2 = (x_hat[..., None] - pts).abs() ** 2 / noise_var[..., None]              # [..., M]
    out = []
    for b in range(nb):
        m1 = bits[:, b].bool()
        out.append(d2[..., ~m1].amin(-1) - d2[..., m1].amin(-1))
    return torch.stack(out, -1)


# ---------------------------------------------------------------- one batch of slots
def pilot_mask(cfg: SysConfig, kind: str, device):
    m = torch.zeros(cfg.n_sym, cfg.n_sc, dtype=torch.bool, device=device)
    for t in cfg.pilots(kind):
        m[t, ::cfg.comb(kind)] = True
    return m


def simulate(cfg: SysConfig, batch, snr_db, speed_kmh, err_scale, pilots="sparse", device="cpu", gen=None,
             bits=None, radar=None, channel="geo", ici=False):
    """One batch of uplink slots. snr_db / speed_kmh / err_scale: tensors [B].
    bits: optional [B,T,K,4] payload (e.g. LDPC codewords on the data REs); random if None.
    radar: None -> synthetic sensing errors at scale err_scale; a preset name from radar.PRESETS
           ('wide', 'mid', 'inband') -> physics-based radar, and err_scale is the radar SNR in dB.
    radar ending in '-bi' (e.g. 'wide-bi'): bistatic mapping from radar object estimates (scene only);
           '-bitrk': same, with a tracked UE position when the radar cannot see the UE.
    channel 'scene-los' / 'scene-nlos': the scene with LoS always present / always blocked.
    channel 'rt' / 'rt-los' / 'rt-nlos': Sionna RT ray-traced Munich paths (data/rt_munich.npz).
    ici: add inter-carrier interference from Doppler (Gaussian approximation: per path, power
           |g|^2 (1 - sinc^2(nu/scs)) leaks out of each subcarrier). The receivers are then given
           the effective noise level n0 + ICI power (as a noise estimator would measure it).
    channel: 'geo' (synthetic few-path model), 'scene' (geometric street scene, stage 2) or
           'cdl-a' ... 'cdl-e' (3GPP 38.901). For CDL the
           channel is built from all rays, while sensing sees only the strongest clusters."""
    geo = None
    if channel == "geo":
        p = sample_paths(cfg, batch, speed_kmh, gen)
        p_sense = p
    elif channel.startswith("scene"):
        from .scene import sample_scene
        pb = {"scene": 0.2, "scene-los": 0.0, "scene-nlos": 1.0}[channel]
        p, p_sense, geo = sample_scene(cfg, batch, speed_kmh, gen, p_block=pb)
    elif channel.startswith("rt"):
        from .rt_channel import sample_rt
        p, p_sense, geo = sample_rt(cfg, batch, speed_kmh, gen, variant=channel)
    else:
        from .cdl_channel import sample_cdl
        p, p_sense = sample_cdl(cfg, batch, speed_kmh, gen, model=channel.split("-")[1].upper())
    H = channel_from_paths(cfg, p)                                               # [B,R,T,K]
    pm = pilot_mask(cfg, pilots, device)                                         # [T,K]
    if bits is None:
        bits = torch.randint(0, 2, (batch, cfg.n_sym, cfg.n_sc, cfg.bits_per_sym), generator=gen, device=device).float()
    x = qam_mod(bits)
    # QPSK pilots (known): fixed pseudo-random pattern
    g = torch.Generator(device="cpu").manual_seed(1234)
    pil = torch.polar(torch.ones(cfg.n_sym, cfg.n_sc),
                      (torch.randint(0, 4, (cfg.n_sym, cfg.n_sc), generator=g) * (math.pi / 2) + math.pi / 4).float())
    pil = pil.to(device).to(torch.complex64)
    x = torch.where(pm, pil, x)
    n0 = 10 ** (-snr_db / 10)                                                    # Es = 1, E|h|^2 = 1
    noise = torch.sqrt(n0 / 2)[:, None, None, None] * torch.complex(
        torch.randn(H.shape, generator=gen, device=device), torch.randn(H.shape, generator=gen, device=device))
    y = H * x[:, None] + noise
    n0_thermal = n0
    if ici:
        g2 = (p["gain"].abs() ** 2) * p["mask"]
        leak = 1 - torch.sinc(p["doppler"] / cfg.scs) ** 2                     # torch.sinc = sin(pi x)/(pi x)
        p_ici = (g2 * leak).sum(1) / g2.sum(1).clamp(min=1e-12)                  # [B], relative to E|h|^2 = 1
        y = y + torch.sqrt(p_ici / 2)[:, None, None, None] * torch.complex(
            torch.randn(H.shape, generator=gen, device=device), torch.randn(H.shape, generator=gen, device=device))
        n0 = n0 + p_ici
    if radar and (radar.endswith("-bi") or radar.endswith("-bitrk")):
        assert geo is not None, "bistatic sensing needs a scene channel"
        from .scene import sense_bistatic
        base, mode = radar.rsplit("-", 1)
        sensed = sense_bistatic(cfg, p, geo, err_scale, base, gen, track=(mode == "bitrk"))
    elif radar:
        from .radar import sense_radar
        sensed = sense_radar(cfg, p_sense, err_scale, radar, gen)
    else:
        sensed = sense(cfg, p_sense, err_scale, gen)
    return dict(y=y, H=H, x=x, bits=bits, pilot_mask=pm, pilot_syms=pil, n0=n0, n0_thermal=n0_thermal,
                paths=p, sensed=sensed)


# ---------------------------------------------------------------- classical channel estimates
def _lin_interp(v, pos, n, dim):
    """Linear interpolation of v (known at sorted integer positions pos along dim) to 0..n-1,
    flat beyond the ends."""
    if len(pos) == 1:
        shape = list(v.shape); shape[dim] = n
        return v.expand(*shape).clone()
    x = torch.arange(n, device=v.device).float()
    pt = pos.float()
    idx = torch.searchsorted(pt, x).clamp(1, len(pt) - 1)
    w = ((x - pt[idx - 1]) / (pt[idx] - pt[idx - 1])).clamp(0, 1)
    v0, v1 = v.index_select(dim, idx - 1), v.index_select(dim, idx)
    shp = [1] * v.dim(); shp[dim] = n
    return v0 + (v1 - v0) * w.view(shp)


def ls_interp(cfg: SysConfig, s):
    """LS at the pilot REs, linear interpolation across frequency (comb patterns), then across
    time (flat extrapolation at the edges)."""
    y, pm, pil = s["y"], s["pilot_mask"], s["pilot_syms"]
    psym = torch.nonzero(pm.any(1)).flatten()
    pk = torch.nonzero(pm[psym[0]]).flatten()                                    # same comb on all pilot symbols
    h_p = y[:, :, psym][:, :, :, pk] / pil[psym][:, pk][None, None]              # [B,R,P,Kp]
    if len(pk) < cfg.n_sc:
        h_p = _lin_interp(h_p, pk, cfg.n_sc, 3)                                   # [B,R,P,K]
    return _lin_interp(h_p, psym, cfg.n_sym, 2)


def sensing_param_estimate(cfg: SysConfig, s, ridge=1.0):
    """Sensing-aided parametric estimate: radar gives (delay, Doppler, angle) per path, the
    unknown path gains are fit to the pilot observations by regularised LS, then the
    channel is rebuilt on the whole grid. This is both a baseline and the SA-NRx prior."""
    se, y, pm, pil = s["sensed"], s["y"], s["pilot_mask"], s["pilot_syms"]
    Phi = path_basis(cfg, se["delay"], se["doppler"], se["aoa"]) * se["mask"][..., None, None, None]  # [B,S,R,T,K]
    B, S = Phi.shape[:2]
    obs = (y / torch.where(pm, pil, torch.ones_like(pil))[None, None])           # LS at every RE
    sel = pm.flatten()
    A = Phi.reshape(B, S, cfg.n_rx, -1)[..., sel].reshape(B, S, -1).transpose(1, 2)   # [B,Np*R,S]
    b = obs.reshape(B, cfg.n_rx, -1)[..., sel].reshape(B, -1)                    # [B,Np*R]
    lam = (ridge * s["n0"])[:, None, None] * torch.eye(S, device=y.device)
    AH = A.conj().transpose(1, 2)
    gram = AH @ A + lam + 1e-6 * torch.eye(S, device=y.device)
    g = torch.linalg.solve(gram, AH @ b[..., None]).squeeze(-1)                  # [B,S]
    return (Phi * g[..., None, None, None]).sum(1)                               # [B,R,T,K]


def mmse_detect(y, h, n0, nb=4):
    """SIMO MMSE combining per RE -> bit logits. y,h [B,R,T,K]."""
    hh = (h.abs() ** 2).sum(1)                                                   # [B,T,K]
    x_hat = (h.conj() * y).sum(1) / (hh + n0[:, None, None])
    gain = hh / (hh + n0[:, None, None])
    x_hat = x_hat / gain.clamp(min=1e-6)                                         # unbiased
    nv = n0[:, None, None] / hh.clamp(min=1e-9)
    return qam_llr(x_hat, nv, nb)                                                # [B,T,K,nb]


def sensing_lmmse_estimate(cfg: SysConfig, s, n_jit=3, width=1.0):
    """Robust sensing-assisted LMMSE (in the spirit of Wang et al., ICC 2025).

    The radar paths define a channel prior: each sensed path is spread into a small
    n_jit^3 grid of (delay, Doppler, angle) hypotheses whose spread is the radar's reported
    uncertainty times the per-unit error sigmas (the 'tolerance factor'). Path gains get a
    Gaussian prior (equal power per sensed path, Gaussian-weighted over the hypotheses), and
    the channel is the LMMSE estimate from the pilots: g = (A^H A + n0 P^-1)^-1 A^H y_p.
    Model-based: no training. Falls back to ~ridge LS when the radar reports near-zero error."""
    se, y, pm, pil = s["sensed"], s["y"], s["pilot_mask"], s["pilot_syms"]
    dev = y.device
    B, S = se["delay"].shape
    rep = se["reported"].clamp(min=0.05)[:, None, None] * width                 # [B,1,1]
    o = torch.linspace(-1, 1, n_jit, device=dev) if n_jit > 1 else torch.zeros(1, device=dev)
    od, of, oa = torch.meshgrid(o, o, o, indexing="ij")
    od, of, oa = od.flatten(), of.flatten(), oa.flatten()                       # [J]
    J = od.numel()
    d = (se["delay"][..., None] + od * cfg.sens_sigma_delay * rep).clamp(min=0)  # [B,S,J]
    f = se["doppler"][..., None] + of * cfg.sens_sigma_doppler * rep
    a = se["aoa"][..., None] + oa * math.radians(cfg.sens_sigma_aoa_deg) * rep
    w = torch.exp(-0.5 * (od ** 2 + of ** 2 + oa ** 2))                         # [J]
    w = w / w.sum()
    m = se["mask"].float()                                                       # [B,S]
    nsens = m.sum(1, keepdim=True).clamp(min=1)
    prior = (m / nsens)[..., None] * w                                           # [B,S,J] power per hypothesis
    Phi = path_basis(cfg, d.reshape(B, -1), f.reshape(B, -1), a.reshape(B, -1))  # [B,SJ,R,T,K]
    prior = prior.reshape(B, -1)
    obs = y / torch.where(pm, pil, torch.ones_like(pil))[None, None]
    sel = pm.flatten()
    A = Phi.reshape(B, S * J, cfg.n_rx, -1)[..., sel].reshape(B, S * J, -1).transpose(1, 2)
    b = obs.reshape(B, cfg.n_rx, -1)[..., sel].reshape(B, -1)
    AH = A.conj().transpose(1, 2)
    pinv = s["n0"][:, None] / prior.clamp(min=1e-6)                             # n0 P^-1 (inactive -> huge)
    gram = AH @ A + torch.diag_embed(pinv).to(A.dtype)
    # Hermitian positive-definite solve on the CPU in double precision: batched complex LU on
    # CUDA (MAGMA cgetrf_batched) crashes with an illegal memory access for these sizes.
    rhs = (AH @ b[..., None]).cpu().to(torch.complex128)
    Lc, info = torch.linalg.cholesky_ex(gram.cpu().to(torch.complex128))
    g = torch.cholesky_solve(rhs, Lc)
    bad = info > 0
    if bad.any():                                                                # rare: fall back to LU
        g[bad] = torch.linalg.solve(gram.cpu().to(torch.complex128)[bad], rhs[bad])
    g = g.squeeze(-1).to(device=dev, dtype=Phi.dtype)
    return (Phi * g[..., None, None, None]).sum(1)


def decision_directed_estimate(cfg: SysConfig, s, llr, kt=3, kf=5):
    """Classical data-aided (decision-directed) channel estimate: soft symbols from the LLRs
    turn every data RE into a noisy pilot, the per-RE estimates are averaged over a kt x kf
    window weighted by symbol reliability. Iterate: llr -> estimate -> mmse_detect -> llr."""
    import torch.nn.functional as F
    nb = cfg.bits_per_sym
    y, n0, pm = s["y"], s["n0"], s["pilot_mask"]
    pts, bits = (v.to(y.device) for v in _TABLES[nb])
    l = llr.detach().float()
    logp = (bits * F.logsigmoid(l)[..., None, :] + (1 - bits) * F.logsigmoid(-l)[..., None, :]).sum(-1)
    p = logp.softmax(-1)
    xb = (p * pts).sum(-1)
    var = ((p * pts.abs() ** 2).sum(-1).real - xb.abs() ** 2).clamp(min=0)
    xb = torch.where(pm, s["pilot_syms"], xb)
    var = torch.where(pm, torch.zeros_like(var), var)
    e = xb.abs() ** 2
    w = e / (e + var + n0[:, None, None])
    hda = y * xb.conj()[:, None] / (e + var + n0[:, None, None])[:, None]
    B, R, T, K = hda.shape
    ker = torch.ones(1, 1, kt, kf, device=y.device)
    pad = (kt // 2, kf // 2)
    hw = hda * w[:, None]
    num = F.conv2d(torch.cat([hw.real, hw.imag], 1).reshape(B * 2 * R, 1, T, K), ker, padding=pad).reshape(B, 2 * R, T, K)
    den = F.conv2d(w[:, None], ker, padding=pad).clamp(min=1e-3)
    h = num / den
    return torch.complex(h[:, :R], h[:, R:])


def dd_iterate(cfg: SysConfig, s, llr, iters=3, kt=3, kf=5, alpha=1.0):
    """iters rounds of decision-directed re-estimation + MMSE detection. alpha scales the final
    LLRs: MMSE detection treats the re-estimated channel as exact, so its LLRs are overconfident;
    alpha < 1 (tuned on validation data) calibrates them for the decoder."""
    for _ in range(iters):
        llr = mmse_detect(s["y"], decision_directed_estimate(cfg, s, llr, kt, kf), s["n0"], cfg.bits_per_sym)
    return alpha * llr
