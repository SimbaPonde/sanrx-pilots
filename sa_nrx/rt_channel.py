"""Stage 3: channels from the Sionna RT ray-traced Munich dataset (see rt_dataset.py).

Each slot picks a random ray-traced UE position and builds:
  rays     all its paths (up to 32): excess delay, complex gain (power normalized to 1, times a
           random common phase), BS-side ULA angle, and a Doppler from a random horizontal
           heading at the slot's speed (v . k_ue / lambda for each path's UE-side direction);
  p_sense  the 7 strongest paths: what an idealized radar that sees uplink paths would sense;
  geo      a 2-D bistatic geometry for scene.sense_bistatic: the UE, its velocity, and the
           first interaction points of the strongest single-interaction paths as scatterers
           (deeper paths cannot be mapped from a monostatic radar and are not sensed).
Variants: 'rt' (test positions), 'rt-los' / 'rt-nlos' (test positions with / without a LoS path),
'rt-train' (training positions). Positions are split 80/20 so evaluation never sees a training position.
"""
import math
import os

import numpy as np
import torch

_DATA = {}
DEFAULT = os.environ.get("SA_NRX_RT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "data", "rt_munich.npz"))


def _load(path, dev):
    key = (path, str(dev))
    if key not in _DATA:
        d = np.load(path)
        t = {k: torch.as_tensor(d[k], device=dev) for k in ("ue", "tau", "valid", "u_bs", "k_ue", "depth", "v1", "los")}
        t["a"] = torch.as_tensor(d["a"], device=dev).to(torch.complex64)
        for k in ("ue", "tau", "u_bs", "k_ue", "v1"):
            t[k] = t[k].float()
        t["has_los"] = t["los"].any(1)
        _DATA[key] = t
    return _DATA[key]


def sample_rt(cfg, batch, speed_kmh, gen=None, variant="rt", path=None, n_scat=None):
    dev = speed_kmh.device
    D = _load(path or DEFAULT, dev)
    N = D["ue"].shape[0]
    cut = int(0.8 * N)                           # positions 0..80% for training, the rest for testing
    pool = torch.arange(N, device=dev)
    los_ok = D["has_los"]
    if variant.startswith("rt-train"):
        pool, los_ok = pool[:cut], los_ok[:cut]
    else:
        pool, los_ok = pool[cut:], los_ok[cut:]
    if variant.endswith("-los"):
        pool = pool[los_ok]
    elif variant.endswith("-nlos"):
        pool = pool[~los_ok]
    idx = pool[torch.randint(0, pool.numel(), (batch,), generator=gen, device=dev)]
    g = lambda k: D[k][idx]
    valid, tau = g("valid"), g("tau")
    first = torch.where(valid, tau, torch.full_like(tau, 1.0)).amin(1, keepdim=True)
    delay = (tau - first).clamp(min=0)
    cp = cfg.cp_ratio / cfg.scs
    mask = valid & (delay <= cp)
    head = torch.rand(batch, generator=gen, device=dev) * 2 * math.pi
    vel3 = (speed_kmh / 3.6)[:, None] * torch.stack([torch.cos(head), torch.sin(head), torch.zeros_like(head)], -1)
    doppler = (g("k_ue") * vel3[:, None]).sum(-1) / cfg.wavelength
    aoa = torch.asin(g("u_bs").clamp(-0.999, 0.999))
    phase = torch.rand(batch, generator=gen, device=dev) * 2 * math.pi
    gain = g("a") * torch.polar(torch.ones_like(phase), phase)[:, None] * mask
    gain = gain / (gain.abs() ** 2).sum(1, keepdim=True).clamp(min=1e-30).sqrt()
    rays = dict(delay=delay, doppler=doppler, aoa=aoa, gain=gain.to(torch.complex64), mask=mask)

    L = cfg.max_paths
    S = (L - 1) if n_scat is None else n_scat
    p_sense = {k: v[:, :L + 1] for k, v in rays.items()}             # paths are stored strongest first

    # bistatic geometry (2-D, BS at the origin)
    los = g("los") & mask
    has_los = los.any(1)
    li = los.float().argmax(1)
    single = (g("depth") == 1) & mask
    # strongest single-interaction paths (already power-sorted): take the first S of them
    order = torch.argsort((~single).float() + torch.arange(single.shape[1], device=dev)[None] * 1e-3, 1)[:, :S]
    s_on = single.gather(1, order)
    pick = lambda x: x.gather(1, order)
    sc = g("v1")[..., :2].gather(1, order[..., None].expand(-1, -1, 2))
    take_l = lambda x: x.gather(1, li[:, None])
    centres = dict(
        delay=torch.cat([take_l(delay), pick(delay)], 1),
        doppler=torch.cat([take_l(doppler), pick(doppler)], 1),
        aoa=torch.cat([take_l(aoa), pick(aoa)], 1),
        gain=torch.cat([take_l(rays["gain"]), pick(rays["gain"])], 1),
        mask=torch.cat([has_los[:, None], s_on], 1))
    geo = dict(ue=g("ue")[:, :2], vel=vel3[:, :2], sc=sc, s_on=s_on,
               rcs=torch.full(s_on.shape, 3.0, device=dev), los_on=has_los, centres=centres)
    return rays, p_sense, geo
