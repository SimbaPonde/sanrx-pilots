"""High-SNR floor study: evaluation and diagnostics.

    python eval_floor.py --ckpt ckf/base.pt ckf/wide.pt ckf/da.pt --out resf/q64

For each checkpoint (named by its file stem) and each --speeds value:
  1. BER vs SNR up to 42 dB, with Perfect CSI and LS as references        -> <out>_s<speed>.csv
  2. BER per OFDM symbol at --sym-snr (where in the slot the errors are)  -> <out>_persym.csv
  3. mean training loss (BCE) per SNR over the training range: what share of
     the loss, and so of the gradient, the high-SNR slots get             -> <out>_lossshare.csv
  4. floor metrics: BER at the top SNR, SNR needed for BER 1e-3 / 1e-4,
     gap to Perfect CSI                                                    -> <out>_summary.csv
Optional --coded R adds 5G LDPC BLER curves (<out>_s<speed>_coded.csv).
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sa_nrx.config import SysConfig
from sa_nrx.link import simulate, ls_interp, mmse_detect, dd_iterate
from sa_nrx.model import build


def load(cfg, path, dev):
    ck = torch.load(path, map_location=dev)
    assert ck.get("bits_per_sym", 4) == cfg.bits_per_sym, f"{path}: wrong modulation"
    net = build(cfg, ck["model"], ch=ck["ch"], llr_feat=ck.get("llr_feat", "clip")).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    return Path(path).stem, ck["pilots"], net


def req_snr(snrs, ber, target):
    """Smallest SNR where BER <= target (log-linear interpolation); nan if never reached."""
    if ber[0] <= target:
        return snrs[0]
    for i in range(1, len(snrs)):
        if ber[i] <= target:
            if ber[i] == 0:                      # no errors counted: conservative, take the grid point
                return snrs[i]
            l0, l1 = math.log10(ber[i - 1]), math.log10(ber[i])
            return snrs[i - 1] + (math.log10(target) - l0) / (l1 - l0) * (snrs[i] - snrs[i - 1])
    return float("nan")


def rx_names(nets, pilots, dd):
    n = ["Perfect CSI", f"LS {pilots}"] + ([f"LS {pilots}+DD{dd}"] if dd else []) + [x for x, _, _ in nets]
    return n + ([f"{x}+DD{dd}" for x, _, _ in nets] if dd else [])


DDP = dict(kt=3, kf=5, alpha=1.0, alpha_net=1.0)   # set from --dd-* options in main()


def receivers(cfg, s, nets, pilots, dd):
    nb = cfg.bits_per_sym
    out = {"Perfect CSI": mmse_detect(s["y"], s["H"], s["n0"], nb),
           f"LS {pilots}": mmse_detect(s["y"], ls_interp(cfg, s), s["n0"], nb)}
    if dd:
        out[f"LS {pilots}+DD{dd}"] = dd_iterate(cfg, s, out[f"LS {pilots}"], dd, DDP["kt"], DDP["kf"], DDP["alpha"])
    for n, _, net in nets:
        out[n] = net(s)
        if dd:
            out[f"{n}+DD{dd}"] = dd_iterate(cfg, s, out[n], dd, DDP["kt"], DDP["kf"], DDP["alpha_net"])
    return out


def run_curve(cfg, nets, pilots, snrs, speed, slots, batch, dev, channel, code=None, dd=0):
    names = rx_names(nets, pilots, dd)
    err = {n: [] for n in names}
    for snr in snrs:
        tot = {n: [0, 0] for n in names}
        for i in range(slots // batch):
            gen = torch.Generator(device=dev).manual_seed(int(2e7 + snr * 1000 + i + speed * 7))
            full = lambda v: torch.full((batch,), float(v), device=dev)
            bits = info = None
            if code is not None:
                info, bits = code.make_bits(batch, gen)
            s = simulate(cfg, batch, full(snr), full(speed), full(0.0), pilots, device=dev, gen=gen,
                         bits=bits, channel=channel)
            with torch.no_grad():
                out = receivers(cfg, s, nets, pilots, dd)
            d = ~s["pilot_mask"]
            for n, lg in out.items():
                if code is not None:
                    blk = (code.decode(lg) != info).any(1)
                    tot[n][0] += blk.sum().item()
                    tot[n][1] += blk.numel()
                else:
                    e = (lg[:, d] > 0).float() != s["bits"][:, d]
                    tot[n][0] += e.sum().item()
                    tot[n][1] += e.numel()
        for n in names:
            err[n].append(tot[n][0] / tot[n][1])
        print(f"  {speed:.0f} km/h  SNR {snr:4.0f}  " + "  ".join(f"{n}: {err[n][-1]:.2e}" for n in names), flush=True)
    return names, err


def per_symbol(cfg, nets, pilots, snr, speed, slots, batch, dev, channel, dd=0):
    names = rx_names(nets, pilots, dd)
    e = {n: torch.zeros(cfg.n_sym) for n in names}
    cnt = 0
    for i in range(slots // batch):
        gen = torch.Generator(device=dev).manual_seed(int(3e7 + i))
        full = lambda v: torch.full((batch,), float(v), device=dev)
        s = simulate(cfg, batch, full(snr), full(speed), full(0.0), pilots, device=dev, gen=gen, channel=channel)
        with torch.no_grad():
            out = receivers(cfg, s, nets, pilots, dd)
        for n, lg in out.items():
            e[n] += ((lg > 0).float() != s["bits"]).float().mean((0, 2, 3)).cpu()
        cnt += 1
    pm = s["pilot_mask"][:, 0].cpu()
    return names, {n: [float("nan") if pm[t] else (v[t] / cnt).item() for t in range(cfg.n_sym)] for n, v in e.items()}


def loss_share(cfg, nets, pilots, lo, hi, slots, batch, dev, channel, split=20.0):
    """Mean BCE per SNR over [lo, hi] at speeds U[3,120]; share of total loss from SNR >= split."""
    snrs = list(np.arange(lo, hi + 0.01, 3.0))
    rows = {n: [] for n, _, _ in nets}
    for snr in snrs:
        acc = {n: 0.0 for n in rows}
        for i in range(slots // batch):
            gen = torch.Generator(device=dev).manual_seed(int(4e7 + snr * 100 + i))
            sp = 3 + 117 * torch.rand(batch, generator=gen, device=dev)
            s = simulate(cfg, batch, torch.full((batch,), float(snr), device=dev), sp,
                         torch.zeros(batch, device=dev), pilots, device=dev, gen=gen, channel=channel)
            d = ~s["pilot_mask"]
            with torch.no_grad():
                for n, _, net in nets:
                    acc[n] += F.binary_cross_entropy_with_logits(net(s)[:, d], s["bits"][:, d]).item()
        for n in rows:
            rows[n].append(acc[n] / (slots // batch))
    share = {n: sum(v for x, v in zip(snrs, r) if x >= split) / max(sum(r), 1e-12) for n, r in rows.items()}
    return snrs, rows, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--qam", type=int, default=64, choices=[16, 64, 256])
    ap.add_argument("--speeds", type=float, nargs="+", default=[30.0, 120.0])
    ap.add_argument("--snrs", type=float, nargs="+", default=list(range(0, 43, 3)))
    ap.add_argument("--slots", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--sym-snr", type=float, default=33.0)
    ap.add_argument("--channel", default="geo")
    ap.add_argument("--coded", type=float, default=0.0, help="LDPC rate; 0 = uncoded only")
    ap.add_argument("--skip-diag", action="store_true", help="only the BER curves")
    ap.add_argument("--dd", type=int, default=0,
                    help="add classical decision-directed refinement (this many iterations) after LS and after each net")
    ap.add_argument("--dd-kt", type=int, default=3, help="DD averaging window, OFDM symbols")
    ap.add_argument("--dd-kf", type=int, default=5, help="DD averaging window, subcarriers")
    ap.add_argument("--dd-alpha", type=float, default=1.0, help="LLR scale after LS+DD")
    ap.add_argument("--dd-alpha-net", type=float, default=1.0, help="LLR scale after NRx+DD")
    ap.add_argument("--dd-json", default=None, help="read kt/kf/iters/alpha/alpha_net from tune_dd.py output")
    ap.add_argument("--no-ber", action="store_true", help="coded BLER only (skip the uncoded curves)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    DDP.update(kt=a.dd_kt, kf=a.dd_kf, alpha=a.dd_alpha, alpha_net=a.dd_alpha_net)
    if a.dd_json:
        import json
        j = json.load(open(a.dd_json))
        DDP.update(kt=j["kt"], kf=j["kf"], alpha=j["alpha"], alpha_net=j["alpha_net"])
        a.dd = j["iters"]
        print("DD settings:", j)
    cfg, dev = SysConfig(bits_per_sym=int(math.log2(a.qam))), a.device
    nets = [load(cfg, p, dev) for p in a.ckpt]
    pil = {k for _, k, _ in nets}
    assert len(pil) == 1, f"all checkpoints must use the same pilots, got {pil}"
    pilots = pil.pop()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = []
    for sp in a.speeds:
        if a.no_ber:
            names = err = None
        else:
            names, err = run_curve(cfg, nets, pilots, a.snrs, sp, a.slots, a.batch, dev, a.channel, dd=a.dd)
        if err is not None:
          with open(f"{out}_s{sp:.0f}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["snr_db"] + names)
            for i, snr in enumerate(a.snrs):
                w.writerow([snr] + [err[n][i] for n in names])
          ref3, ref4 = req_snr(a.snrs, err["Perfect CSI"], 1e-3), req_snr(a.snrs, err["Perfect CSI"], 1e-4)
          for n in names:
            r3, r4 = req_snr(a.snrs, err[n], 1e-3), req_snr(a.snrs, err[n], 1e-4)
            summary.append(dict(receiver=n, speed=sp, ber_top=err[n][-1], snr_1e3=r3, snr_1e4=r4,
                                gap_1e3=r3 - ref3, gap_1e4=r4 - ref4))
        if a.coded:
            from sa_nrx.coding import SlotCode
            from sa_nrx.link import pilot_mask
            code = SlotCode(cfg, pilot_mask(cfg, pilots, dev), rate=a.coded, device=dev)
            names, bl = run_curve(cfg, nets, pilots, a.snrs, sp, a.slots, a.batch, dev, a.channel, code=code, dd=a.dd)
            with open(f"{out}_s{sp:.0f}_coded.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["snr_db"] + names)
                for i, snr in enumerate(a.snrs):
                    w.writerow([snr] + [bl[n][i] for n in names])
            for n in names:
                summary.append(dict(receiver=n, speed=sp, ber_top=bl[n][-1], snr_1e3=float("nan"),
                                    snr_1e4=float("nan"), gap_1e3=float("nan"), gap_1e4=float("nan"),
                                    bler_snr_1e1=req_snr(a.snrs, bl[n], 1e-1)))
    with open(f"{out}_summary.csv", "w", newline="") as f:
        keys = ["receiver", "speed", "ber_top", "snr_1e3", "snr_1e4", "gap_1e3", "gap_1e4", "bler_snr_1e1"]
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(summary)

    if not a.skip_diag:
        names, ps = per_symbol(cfg, nets, pilots, a.sym_snr, max(a.speeds), a.slots, a.batch, dev, a.channel, dd=a.dd)
        with open(f"{out}_persym.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["symbol"] + names)
            for t in range(cfg.n_sym):
                w.writerow([t] + [ps[n][t] for n in names])
        snrs, rows, share = loss_share(cfg, nets, pilots, -2.0, 40.0, a.slots // 2, a.batch, dev, a.channel)
        with open(f"{out}_lossshare.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["snr_db"] + list(rows))
            for i, snr in enumerate(snrs):
                w.writerow([snr] + [rows[n][i] for n in rows])
            w.writerow(["share_ge_20dB"] + [share[n] for n in rows])
        print("loss share from SNR >= 20 dB:", {n: round(v, 4) for n, v in share.items()})
    print("wrote", f"{out}_*.csv")


if __name__ == "__main__":
    main()
