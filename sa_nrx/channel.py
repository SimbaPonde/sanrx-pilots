"""Geometric multipath SIMO-OFDM channel and sensing estimates of its paths.

Every channel is built from a list of paths (delay, Doppler, angle, gain), so the
same list gives the channel AND the ground truth a radar would try to measure.
Assumption: the channel is constant within one OFDM symbol (no ICI); at 30 kHz
SCS and <= 120 km/h, max Doppler / SCS is about 1.3 %, so this is mild.
"""
import math
import torch

from .config import SysConfig

TWO_PI = 2 * math.pi


def sample_paths(cfg: SysConfig, batch: int, speed_kmh: torch.Tensor, gen=None):
    """Random paths. Returns dict of [B, L] tensors + mask; path 0 is the strongest (LoS-like)."""
    L = cfg.max_paths
    dev = speed_kmh.device
    n = torch.randint(cfg.min_paths, cfg.max_paths + 1, (batch,), generator=gen, device=dev)
    mask = torch.arange(L, device=dev)[None, :] < n[:, None]

    delay = torch.rand(batch, L, generator=gen, device=dev) * cfg.max_delay
    delay[:, 0] = torch.rand(batch, generator=gen, device=dev) * 0.1e-6   # first path arrives early
    aoa = (torch.rand(batch, L, generator=gen, device=dev) * 2 - 1) * math.radians(cfg.max_aoa_deg)
    move_dir = torch.rand(batch, L, generator=gen, device=dev) * TWO_PI
    fd_max = (speed_kmh / 3.6) / cfg.wavelength                             # [B]
    doppler = fd_max[:, None] * torch.cos(move_dir)

    power = torch.exp(-delay / cfg.delay_decay) * (0.5 + torch.rand(batch, L, generator=gen, device=dev))
    power[:, 0] = power[:, 0] * 3.0                                          # dominant first path
    power = power * mask
    power = power / power.sum(1, keepdim=True)
    phase = torch.rand(batch, L, generator=gen, device=dev) * TWO_PI
    gain = torch.sqrt(power) * torch.exp(1j * phase)

    return dict(delay=delay, doppler=doppler, aoa=aoa, gain=gain.to(torch.complex64), mask=mask)


def path_basis(cfg: SysConfig, delay, doppler, aoa):
    """Per-path response on the whole grid: [B, L, n_rx, n_sym, n_sc] (complex64)."""
    dev = delay.device
    r = torch.arange(cfg.n_rx, device=dev, dtype=torch.float32)
    t = torch.arange(cfg.n_sym, device=dev, dtype=torch.float32) * cfg.sym_time
    k = torch.arange(cfg.n_sc, device=dev, dtype=torch.float32) * cfg.scs
    ph_a = math.pi * r[None, None, :] * torch.sin(aoa)[..., None]           # [B,L,R]
    ph_t = TWO_PI * doppler[..., None] * t                                   # [B,L,T]
    ph_f = -TWO_PI * delay[..., None] * k                                    # [B,L,K]
    phase = ph_a[..., :, None, None] + ph_t[..., None, :, None] + ph_f[..., None, None, :]
    return torch.polar(torch.ones_like(phase), phase)


def channel_from_paths(cfg: SysConfig, p, chunk=48) -> torch.Tensor:
    """H: [B, n_rx, n_sym, n_sc]. Paths are summed in chunks to bound memory (CDL: ~300 rays)."""
    H = 0
    for i in range(0, p["delay"].shape[1], chunk):
        sl = slice(i, i + chunk)
        basis = path_basis(cfg, p["delay"][:, sl], p["doppler"][:, sl], p["aoa"][:, sl])
        g = (p["gain"][:, sl] * p["mask"][:, sl])[..., None, None, None]
        H = H + (basis * g).sum(1)
    return H


def sense(cfg: SysConfig, p, err_scale: torch.Tensor, gen=None):
    """Radar estimates of the paths: noisy delay/Doppler/angle, missed and false paths.
    Gains are NOT sensed (radar sees the geometry, not the communication path gains).
    Returns dict of [B, S] tensors (S = cfg.max_sensed) + mask."""
    B, L = p["delay"].shape
    S = cfg.max_sensed
    dev = p["delay"].device
    s = err_scale[:, None]

    d = p["delay"] + torch.randn(B, L, generator=gen, device=dev) * cfg.sens_sigma_delay * s
    f = p["doppler"] + torch.randn(B, L, generator=gen, device=dev) * cfg.sens_sigma_doppler * s
    a = p["aoa"] + torch.randn(B, L, generator=gen, device=dev) * math.radians(cfg.sens_sigma_aoa_deg) * s
    d = d.clamp(min=0.0)
    keep = p["mask"] & (torch.rand(B, L, generator=gen, device=dev) >= cfg.sens_p_miss * s)

    # one optional false path per slot
    false_on = torch.rand(B, generator=gen, device=dev) < cfg.sens_p_false * err_scale
    fd = torch.rand(B, generator=gen, device=dev) * cfg.max_delay
    ff = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * p["doppler"].abs().amax(1).clamp(min=1.0)
    fa = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * math.radians(cfg.max_aoa_deg)

    out = {k: torch.zeros(B, S, device=dev) for k in ("delay", "doppler", "aoa")}
    out["mask"] = torch.zeros(B, S, dtype=torch.bool, device=dev)
    out["delay"][:, :L], out["doppler"][:, :L], out["aoa"][:, :L] = d, f, a
    out["mask"][:, :L] = keep
    out["delay"][:, L], out["doppler"][:, L], out["aoa"][:, L] = fd, ff, fa
    out["mask"][:, L] = false_on
    # the radar's own reported uncertainty (e.g. from its estimation SNR / CRB): the true
    # error scale, miscalibrated by about +/-25 %, so the receiver never gets it exactly
    out["reported"] = err_scale * torch.exp(0.25 * torch.randn(B, generator=gen, device=dev))
    return out
