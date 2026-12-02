"""Paper 3: pilot reduction. Coded BLER and goodput per pilot pattern, receiver and sensing error.

    python p3_eval.py --ckpt ck/*.pt --switch-json res/switch_*.json --dd-json res/dd16.json \
        --speeds 120 350 --errs 0 1 2 4 --rates 0.5 0.75 --out res/p3

Receivers, for every pilot pattern found in the checkpoints:
  Perfect CSI | LS | LS+DD (classical decision-directed, tuned) | Sensing-LMMSE (classical, radar) |
  NRx | DA-NRx | SA-DA-NRx (radar + data-aided) | Switch (SA-DA-NRx if the radar's reported
  uncertainty < tau, else DA-NRx)
Goodput = (1 - BLER) * k, the information bits delivered per slot (k = rate x coded bits that fit
in the data REs of that pilot pattern, so lighter pilots carry more bits).
Writes <out>_s<speed>_e<err>_r<rate>.csv (BLER), <out>_goodput.csv (all points) and
<out>_summary.csv (best goodput per receiver and SNR over the code rates).
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from sa_nrx.config import SysConfig
from sa_nrx.link import (simulate, ls_interp, mmse_detect, dd_iterate, sensing_lmmse_estimate, pilot_mask)
from sa_nrx.coding import SlotCode
from eval_floor import load

ROLE = {"nrx": "NRx", "nrx-da": "DA-NRx", "sac-da": "SA-DA-NRx", "sac": "SA-NRx+conf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--switch-json", nargs="*", default=[], help="tune_switch.py outputs (one per pattern)")
    ap.add_argument("--dd-json", default=None, help="tune_dd.py output (DD window/iterations/LLR scale)")
    ap.add_argument("--qam", type=int, default=16)
    ap.add_argument("--speeds", type=float, nargs="+", default=[120, 350])
    ap.add_argument("--errs", type=float, nargs="+", default=[0, 1, 2, 4])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.5, 0.75])
    ap.add_argument("--snrs", type=float, nargs="+", default=list(range(0, 31, 3)))
    ap.add_argument("--slots", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--channel", default="geo", help="geo | cdl-a | cdl-d | rt | rt-los | rt-nlos | scene ...")
    ap.add_argument("--radar", default=None,
                    help="physical radar preset (wide | mid | inband, or wide-bi / wide-bitrk for bistatic mapping "
                         "on scene/rt channels); --errs are then radar SNRs in dB")
    ap.add_argument("--no-ici", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="evaluate the checkpoints trained with this seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg, dev = SysConfig(bits_per_sym=int(math.log2(a.qam))), a.device
    nb, ici = cfg.bits_per_sym, not a.no_ici

    nets = defaultdict(dict)                                     # pattern -> role -> net
    for p in a.ckpt:
        ck = torch.load(p, map_location="cpu")
        if ck.get("seed", 0) != a.seed:
            continue                                             # other seeds: evaluate separately
        name, pil, net = load(cfg, p, dev)
        nets[pil][ROLE[ck["model"]]] = net
    taus = {}
    for f in a.switch_json:
        j = json.load(open(f))
        pil = torch.load(j["sa"], map_location="cpu")["pilots"] if Path(j["sa"]).exists() else Path(f).stem.split("_", 1)[1]
        taus[pil] = (j["tau"], j["temp"])
    dd = dict(iters=3, kt=3, kf=5, alpha=1.0)
    if a.dd_json:
        j = json.load(open(a.dd_json))
        dd = dict(iters=j["iters"], kt=j["kt"], kf=j["kf"], alpha=j["alpha"])
    pats = sorted(nets, key=lambda k: -cfg.pilot_overhead(k))
    print("patterns:", {k: f"{100 * cfg.pilot_overhead(k):.1f}% pilots, nets {sorted(nets[k])}" for k in pats})
    print("switch taus:", taus, " DD:", dd)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in a.speeds:
        for rate in a.rates:
            codes = {k: SlotCode(cfg, pilot_mask(cfg, k, dev), rate=rate, device=dev) for k in pats}
            res = defaultdict(lambda: defaultdict(lambda: [0, 0]))    # (err, snr) -> rx -> [blk err, blks]
            for snr in a.snrs:
                for i in range(a.slots // a.batch):
                    for k in pats:
                        code = codes[k]
                        base = {}
                        for ie, er in enumerate(a.errs):
                            gen = torch.Generator(device=dev).manual_seed(int(9e7 + snr * 1000 + sp * 7 + i))
                            u, bits = code.make_bits(a.batch, gen)
                            full = lambda v: torch.full((a.batch,), float(v), device=dev)
                            s = simulate(cfg, a.batch, full(snr), full(sp), full(er), k, device=dev, gen=gen,
                                         bits=bits, channel=a.channel, ici=ici, radar=a.radar)
                            with torch.no_grad():
                                if ie == 0:                      # receivers that ignore the radar: once
                                    lls = mmse_detect(s["y"], ls_interp(cfg, s), s["n0"], nb)
                                    base = {"Perfect CSI": mmse_detect(s["y"], s["H"], s["n0"], nb), "LS": lls,
                                            "LS+DD": dd_iterate(cfg, s, lls, dd["iters"], dd["kt"], dd["kf"], dd["alpha"])}
                                    for r in ("NRx", "DA-NRx"):
                                        if r in nets[k]:
                                            base[r] = nets[k][r](s)
                                o = dict(base)
                                o["Sensing-LMMSE"] = mmse_detect(s["y"], sensing_lmmse_estimate(cfg, s), s["n0"], nb)
                                if "SA-DA-NRx" in nets[k]:
                                    o["SA-DA-NRx"] = nets[k]["SA-DA-NRx"](s)
                                    if "DA-NRx" in o:
                                        tau, temp = taus.get(k, (2.0, 0.0))
                                        rep = s["sensed"]["reported"]
                                        w = (torch.sigmoid((tau - rep) / temp) if temp > 0 else (rep < tau).float())[:, None, None, None]
                                        o["Switch"] = w * o["SA-DA-NRx"] + (1 - w) * o["DA-NRx"]
                            for r, lg in o.items():
                                blk = (code.decode(lg) != u).any(1)
                                t = res[(er, snr)][f"{k}|{r}"]
                                t[0] += blk.sum().item()
                                t[1] += blk.numel()
                print(f"{sp:.0f} km/h  rate {rate}  SNR {snr:4.0f}  " + "  ".join(
                    f"{kr}: {v[0] / max(v[1], 1):.2e}" for kr, v in res[(a.errs[0], snr)].items()), flush=True)
            for er in a.errs:
                names = sorted({kr for (e, _), d in res.items() if e == er for kr in d})
                with open(f"{out}_s{sp:.0f}_e{er:g}_r{rate:g}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["snr_db"] + names)
                    for snr in a.snrs:
                        w.writerow([snr] + [res[(er, snr)][n][0] / max(res[(er, snr)][n][1], 1) for n in names])
                for snr in a.snrs:
                    for n in names:
                        k, r = n.split("|")
                        bler = res[(er, snr)][n][0] / max(res[(er, snr)][n][1], 1)
                        rows.append(dict(speed=sp, err=er, rate=rate, snr=snr, pattern=k, receiver=r,
                                         overhead=cfg.pilot_overhead(k), k=codes[k].k, bler=bler,
                                         goodput=(1 - bler) * codes[k].k))
    with open(f"{out}_goodput.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # best goodput over code rates (simple link adaptation) per speed, err, snr, pattern, receiver
    best = {}
    for r in rows:
        key = (r["speed"], r["err"], r["snr"], r["pattern"], r["receiver"])
        if key not in best or r["goodput"] > best[key]["goodput"]:
            best[key] = r
    with open(f"{out}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(best.values(), key=lambda r: (r["speed"], r["err"], r["snr"], -r["goodput"])))
    print("wrote", f"{out}_*.csv")


if __name__ == "__main__":
    main()
