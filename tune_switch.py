"""Pick the Switch threshold (tau) and softness (temp) on VALIDATION slots.

The test sweep in evaluate.py uses seeds 1e6 + ...; this script uses 7e6 + ..., so the
chosen (tau, temp) is never fit to the slots it is reported on.

    python tune_switch.py --nrx ckpt/nrx_mid.pt --sa ckpt/sac_mid.pt --out results/switch.json
    python tune_switch.py --classical --pilots mid --temps 0 --out results/switch_classical.json
      (--classical: LS vs sensing-LMMSE instead of NRx vs SA-NRx, for the classical-switch baseline)

Objective: mean over (speed, error, SNR) of log10(BER_switch / BER_nrx)  [lower = better],
plus a penalty on any grid point where the switch is worse than NRx (we want 'never worse').
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from sa_nrx.config import SysConfig
from sa_nrx.link import simulate, ls_interp, sensing_lmmse_estimate, mmse_detect
from evaluate import load, qam_from_ckpts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrx")
    ap.add_argument("--sa")
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--channel", default="geo")
    ap.add_argument("--ici", action="store_true", help="simulate Doppler inter-carrier interference")
    ap.add_argument("--pilots", default="mid", help="pilot pattern for --classical")
    ap.add_argument("--speeds", type=float, nargs="+", default=[30, 120])
    ap.add_argument("--errs", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2, 2.5, 3, 4])
    ap.add_argument("--snrs", type=float, nargs="+", default=[7, 10, 13, 16, 19, 22])
    ap.add_argument("--slots", type=int, default=600)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--taus", type=float, nargs="+", default=[1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4])
    ap.add_argument("--penalty", type=float, default=3.0)
    ap.add_argument("--out", default="results/switch.json")
    ap.add_argument("--qam", type=int, default=None, choices=[4, 16, 64, 256],
                    help="modulation order (default: from the checkpoints, else 16)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg, dev = SysConfig(bits_per_sym=qam_from_ckpts([a.nrx, a.sa], a.qam)), a.device
    if a.classical:
        kind = a.pilots
        nrx = lambda s: mmse_detect(s["y"], ls_interp(cfg, s), s["n0"], cfg.bits_per_sym)
        sa = lambda s: mmse_detect(s["y"], sensing_lmmse_estimate(cfg, s), s["n0"], cfg.bits_per_sym)
    else:
        n_nrx, kind, nrx = load(cfg, a.nrx, dev)
        n_sa, kind2, sa = load(cfg, a.sa, dev)
        assert kind == kind2, "both models must use the same pilot pattern"
    cands = list(itertools.product(a.taus, a.temps))
    # errors[cand][point] and errors of NRx per point
    e_sw = {c: [] for c in cands}
    e_nrx = []
    for sp, er, snr in itertools.product(a.speeds, a.errs, a.snrs):
        tot_n, tot_c, cnt = 0, {c: 0 for c in cands}, 0
        for i in range(a.slots // a.batch):
            gen = torch.Generator(device=dev).manual_seed(int(7e6 + sp * 1e4 + er * 1e3 + snr * 10 + i))
            B = a.batch
            full = lambda v: torch.full((B,), float(v), device=dev)
            s = simulate(cfg, B, full(snr), full(sp), full(er), kind, device=dev, gen=gen, channel=a.channel, ici=a.ici)
            with torch.no_grad():
                ln, ls = nrx(s), sa(s)
            d = ~s["pilot_mask"]
            bits = s["bits"][:, d]
            ln, ls = ln[:, d], ls[:, d]
            rep = s["sensed"]["reported"][:, None, None]
            tot_n += ((ln > 0).float() != bits).sum().item()
            cnt += bits.numel()
            for tau, temp in cands:
                w = torch.sigmoid((tau - rep) / temp) if temp > 0 else (rep < tau).float()
                tot_c[(tau, temp)] += (((w * ls + (1 - w) * ln) > 0).float() != bits).sum().item()
        floor = 0.5 / cnt                                    # avoid log(0)
        e_nrx.append(max(tot_n / cnt, floor))
        for c in cands:
            e_sw[c].append(max(tot_c[c] / cnt, floor))
        print(f"{sp:4.0f} km/h  err {er:3.1f}  {snr:4.0f} dB  NRx {e_nrx[-1]:.2e}", flush=True)

    rows = []
    for c in cands:
        r = [math.log10(x / y) for x, y in zip(e_sw[c], e_nrx)]
        score = sum(r) / len(r) + a.penalty * sum(max(0.0, v) for v in r) / len(r)
        rows.append((score, c, max(r)))
    rows.sort()
    print("\n  tau  temp   score   worst log10 ratio")
    for score, (tau, temp), worst in rows[:10]:
        print(f"{tau:5.2f} {temp:5.2f} {score:+.4f}  {worst:+.3f}")
    best = rows[0][1]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"tau": best[0], "temp": best[1], "nrx": a.nrx, "sa": a.sa, "classical": a.classical,
               "table": [{"tau": t, "temp": T, "score": s, "worst": w} for s, (t, T), w in rows]},
              open(out, "w"), indent=1)
    print(f"\nbest: tau={best[0]}  temp={best[1]}  -> {out}")
    if a.classical:
        print(f"use:  python evaluate.py ... --classical-tau {best[0]}")
    else:
        print(f"use:  python evaluate.py ... --switch-tau {best[0]} --switch-temp {best[1]}")


if __name__ == "__main__":
    main()
