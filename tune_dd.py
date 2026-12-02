"""Tune the classical decision-directed (DD) baseline on validation slots (seeds unused by any test).

    python tune_dd.py --ckpt ckf/f_da128.pt --qam 64 --out resf/dd.json

1. Window (kt symbols x kf subcarriers) and iteration count: minimise the mean log10 BER of
   LS+DD over SNR 18..36 dB at 30/120 km/h (the range where DD helps). The same search is
   reported for NRx+DD with --ckpt, for reference.
2. LLR scale alpha (calibration for the LDPC decoder): minimise the BCE of alpha * LLR over
   SNR 15..36 dB, separately for LS+DD and NRx+DD.
Writes {kt, kf, iters, alpha, alpha_net, ...} and the full grid to <out> and <out>.csv.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from sa_nrx.config import SysConfig
from sa_nrx.link import simulate, ls_interp, mmse_detect, decision_directed_estimate
from eval_floor import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="NRx checkpoint for the hybrid NRx+DD (optional)")
    ap.add_argument("--qam", type=int, default=64)
    ap.add_argument("--pilots", default="mid")
    ap.add_argument("--snrs", type=float, nargs="+", default=[18, 21, 24, 27, 30, 36])
    ap.add_argument("--speeds", type=float, nargs="+", default=[30, 120])
    ap.add_argument("--kts", type=int, nargs="+", default=[1, 3, 5, 7])
    ap.add_argument("--kfs", type=int, nargs="+", default=[3, 5, 9, 15, 25])
    ap.add_argument("--iters", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
    ap.add_argument("--slots", type=int, default=600)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--channel", default="geo")
    ap.add_argument("--ici", action="store_true", help="simulate Doppler inter-carrier interference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg, dev = SysConfig(bits_per_sym=int(math.log2(a.qam))), a.device
    nb = cfg.bits_per_sym
    net = load(cfg, a.ckpt, dev)[2] if a.ckpt else None
    starts = ["LS"] + (["NRx"] if net else [])
    imax = max(a.iters)

    def batches(snrs, speeds, seed0):
        for sp in speeds:
            for snr in snrs:
                for i in range(a.slots // a.batch):
                    gen = torch.Generator(device=dev).manual_seed(int(seed0 + snr * 1000 + sp * 10 + i))
                    full = lambda v: torch.full((a.batch,), float(v), device=dev)
                    yield sp, snr, simulate(cfg, a.batch, full(snr), full(sp), full(0.0), a.pilots,
                                            device=dev, gen=gen, channel=a.channel, ici=a.ici)

    # ---- 1. window and iterations
    err = {}   # (start, kt, kf, it, sp, snr) -> [errors, bits]
    with torch.no_grad():
        for sp, snr, s in batches(a.snrs, a.speeds, 7e7):
            d = ~s["pilot_mask"]
            l0 = {"LS": mmse_detect(s["y"], ls_interp(cfg, s), s["n0"], nb)}
            if net:
                l0["NRx"] = net(s)
            for st in starts:
                for kt in a.kts:
                    for kf in a.kfs:
                        l = l0[st]
                        for it in range(1, imax + 1):
                            l = mmse_detect(s["y"], decision_directed_estimate(cfg, s, l, kt, kf), s["n0"], nb)
                            if it in a.iters:
                                e = err.setdefault((st, kt, kf, it, sp, snr), [0, 0])
                                e[0] += ((l[:, d] > 0).float() != s["bits"][:, d]).sum().item()
                                e[1] += s["bits"][:, d].numel()
        print("grid done", flush=True)
    rows = []
    for st in starts:
        for kt in a.kts:
            for kf in a.kfs:
                for it in a.iters:
                    bers = [max(err[(st, kt, kf, it, sp, snr)][0], 0.5) / err[(st, kt, kf, it, sp, snr)][1]
                            for sp in a.speeds for snr in a.snrs]
                    rows.append(dict(start=st, kt=kt, kf=kf, iters=it,
                                     score=sum(math.log10(b) for b in bers) / len(bers)))
    best = {st: min((r for r in rows if r["start"] == st), key=lambda r: r["score"]) for st in starts}
    ref = {st: next((r for r in rows if r["start"] == st and (r["kt"], r["kf"], r["iters"]) == (3, 5, 3)), best[st])
           for st in starts}
    for st in starts:
        print(f"{st}+DD best: kt={best[st]['kt']} kf={best[st]['kf']} iters={best[st]['iters']} "
              f"mean log10 BER {best[st]['score']:.3f}  (F2 default 3x5x3: {ref[st]['score']:.3f})")
    kt, kf, iters = best["LS"]["kt"], best["LS"]["kf"], best["LS"]["iters"]

    # ---- 2. LLR scale, with the chosen window
    bce = {(st, al): [0.0, 0] for st in starts for al in a.alphas}
    with torch.no_grad():
        for sp, snr, s in batches([15, 18, 21, 24, 27, 30, 36], [120], 8e7):
            d = ~s["pilot_mask"]
            l0 = {"LS": mmse_detect(s["y"], ls_interp(cfg, s), s["n0"], nb)}
            if net:
                l0["NRx"] = net(s)
            for st in starts:
                l = l0[st]
                for _ in range(iters):
                    l = mmse_detect(s["y"], decision_directed_estimate(cfg, s, l, kt, kf), s["n0"], nb)
                for al in a.alphas:
                    v = F.binary_cross_entropy_with_logits(al * l[:, d], s["bits"][:, d]).item()
                    bce[(st, al)][0] += v
                    bce[(st, al)][1] += 1
    alpha = {st: min(a.alphas, key=lambda al: bce[(st, al)][0] / bce[(st, al)][1]) for st in starts}
    for st in starts:
        m = lambda al: bce[(st, al)][0] / bce[(st, al)][1]
        print(f"{st}+DD LLR scale: alpha={alpha[st]}  BCE {m(alpha[st]):.4f}" +
              (f"  (alpha=1: {m(1.0):.4f})" if 1.0 in a.alphas else ""))

    out = dict(kt=kt, kf=kf, iters=iters, alpha=alpha["LS"], alpha_net=alpha.get("NRx", alpha["LS"]),
               best_net_window=({k: best["NRx"][k] for k in ("kt", "kf", "iters")} if net else None),
               score_ls=best["LS"]["score"], score_ls_default=ref["LS"]["score"],
               bce={f"{st}_{al}": bce[(st, al)][0] / bce[(st, al)][1] for st in starts for al in a.alphas})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["start", "kt", "kf", "iters", "score"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
