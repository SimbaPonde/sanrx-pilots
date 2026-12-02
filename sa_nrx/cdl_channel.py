"""3GPP TR 38.901 CDL channels (A-E) in the same path format as channel.py.

Each cluster is 20 rays with the standard 38.901 ray offsets (Table 7.5-3) scaled by the
cluster angle spreads; for an LoS model the first table entry is a single specular ray.
Uplink: the BS receive angle is the table's departure angle (BS side), the UE-side angle
(which sets each ray's Doppler) is the table's arrival angle. Per slot the BS array
orientation, the UE heading and the per-ray phases are random; delays are scaled by the
delay spread (default 100 ns, 38.901 'short'). Azimuth only (ULA, no elevation).

Returns (rays, clusters):
  rays      all rays -> the true channel
  clusters  the strongest clusters as single paths (power-weighted centroid) -> what a radar
            can resolve. Sensing works on clusters; the channel has diffuse rays inside them,
            which is exactly the mismatch a real radar prior has.
"""
import json
import math
from pathlib import Path

import torch

_OFF = torch.tensor([0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551])
RAY_OFFSETS = torch.cat([_OFF, -_OFF])                                           # 20 rays, x c_AS (deg)
_TABLES = {}


def table(model):
    if model not in _TABLES:
        _TABLES[model] = json.load(open(Path(__file__).parent / "cdl" / f"CDL-{model}.json"))
    return _TABLES[model]


def sample_cdl(cfg, batch, speed_kmh, gen=None, model="C", ds=100e-9, n_sense=6, rays_per_cluster=20):
    t = table(model)
    dev = speed_kmh.device
    los = bool(t["los"])
    delays = torch.tensor(t["delays"], device=dev) * ds
    pw = 10 ** (torch.tensor(t["powers"], device=dev) / 10)
    bs_ang = torch.deg2rad(torch.tensor(t["aod"], device=dev))                    # BS side
    ue_ang = torch.deg2rad(torch.tensor(t["aoa"], device=dev))                    # UE side
    C = len(t["delays"])
    off = RAY_OFFSETS.to(dev)[:rays_per_cluster]
    R = off.numel()
    uni = lambda *sh: torch.rand(*sh, generator=gen, device=dev)

    # per-cluster ray angles; random coupling of BS-side and UE-side offsets
    perm = torch.argsort(uni(batch, C, R), -1)
    bs_off = math.radians(t["cASD"]) * off[None, None, :].expand(batch, C, R)
    ue_off = math.radians(t["cASA"]) * off.gather(0, perm.flatten() % R).reshape(batch, C, R)
    ray_pw = (pw / R)[None, :, None].expand(batch, C, R).clone()
    if los:                                                                       # specular LoS: 1 ray
        bs_off[:, 0], ue_off[:, 0] = 0.0, 0.0
        ray_pw[:, 0, 1:] = 0.0
        ray_pw[:, 0, 0] = pw[0]
    ray_pw = ray_pw / ray_pw.sum((1, 2), keepdim=True)

    bs_rot = (uni(batch) * 2 - 1) * math.pi                                       # array orientation
    heading = uni(batch) * 2 * math.pi
    a_bs = bs_ang[None, :, None] + bs_off + bs_rot[:, None, None]                 # [B,C,R]
    a_ue = ue_ang[None, :, None] + ue_off
    fd = (speed_kmh / 3.6) / cfg.wavelength
    dop = fd[:, None, None] * torch.cos(a_ue - heading[:, None, None])
    aoa = torch.asin(torch.sin(a_bs))                                             # ULA sees sin(angle)
    dly = delays[None, :, None].expand(batch, C, R)
    phase = uni(batch, C, R) * 2 * math.pi
    gain = torch.sqrt(ray_pw) * torch.exp(1j * phase)
    mask = ray_pw > 0
    rays = dict(delay=dly.reshape(batch, -1).contiguous(), doppler=dop.reshape(batch, -1),
                aoa=aoa.reshape(batch, -1), gain=gain.reshape(batch, -1).to(torch.complex64),
                mask=mask.reshape(batch, -1))

    # clusters as a radar would see them: power-weighted centroids, strongest n_sense
    cp = ray_pw.sum(-1)                                                           # [B,C]
    w = ray_pw / cp[..., None].clamp(min=1e-12)
    cl = dict(delay=delays[None].expand(batch, C),
              doppler=(w * dop).sum(-1),
              aoa=torch.asin(torch.sin(bs_ang[None] + bs_rot[:, None])),
              power=cp)
    top = torch.argsort(cp, 1, descending=True)[:, :n_sense]
    g = lambda x: x.gather(1, top)
    clusters = dict(delay=g(cl["delay"]), doppler=g(cl["doppler"]), aoa=g(cl["aoa"]),
                    gain=torch.sqrt(g(cl["power"])).to(torch.complex64),
                    mask=torch.ones(batch, n_sense, dtype=torch.bool, device=dev))
    return rays, clusters
