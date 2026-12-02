"""Train a pilot-only neural receiver (NRx) or a sensing-aided one (SA-NRx).

    python train.py --model sa  --pilots sparse --steps 20000 --out ckpt/sa_sparse.pt
    python train.py --model nrx --pilots sparse --steps 20000 --out ckpt/nrx_sparse.pt
    python train.py --model nrx --pilots dense  --steps 20000 --out ckpt/nrx_dense.pt

Each step draws fresh slots: SNR ~ U[snr_lo, snr_hi] dB, speed ~ U[3, 120] km/h,
sensing error scale ~ U[0, err_hi] (training on noisy sensing = robustness, RQ3).
"""
import argparse
import random
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sa_nrx.config import SysConfig
from sa_nrx.link import simulate
from sa_nrx.model import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nrx", "sa", "sac", "nrx-da", "sac-da", "nrx-genie"], required=True,
                    help="nrx = pilots only, sa = + sensing, sac = + sensing and radar confidence, "
                         "nrx-da = two-pass data-aided NRx, nrx-genie = NRx given the true channel (diagnostic)")
    ap.add_argument("--llr-feat", choices=["clip", "scaled"], default="clip",
                    help="LLR input feature: clipped (original) or noise-scaled (no high-SNR saturation)")
    ap.add_argument("--loss-balance", action="store_true",
                    help="weight each slot's BCE by 1/running mean BCE of its 3 dB SNR bin, so high-SNR "
                         "slots (few errors, tiny loss) are not drowned out by low-SNR ones")
    ap.add_argument("--pilots", default="sparse",
                    help="sparse | mid | dense, optionally with a frequency comb, e.g. mid-c2 (every 2nd subcarrier)")
    ap.add_argument("--ici", action="store_true", help="simulate Doppler inter-carrier interference (high speed)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--snr", type=float, nargs=2, default=(-2.0, 25.0))
    ap.add_argument("--speed", type=float, nargs=2, default=(3.0, 120.0))
    ap.add_argument("--err-hi", type=float, default=None, help="max training sensing error (default 2; 4 for sac)")
    ap.add_argument("--qam", type=int, default=16, choices=[4, 16, 64, 256])
    ap.add_argument("--channel", default="geo",
                    help="geo | cdl-a..cdl-e | comma list sampled per step, e.g. geo,cdl-c,cdl-d")
    ap.add_argument("--sense-dropout", type=float, default=None, help="prob. of a slot without sensing (default 0; 0.15 for sac)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1000, help="checkpoint period (resume after a disconnect)")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        print("already trained:", out)
        return
    partial = out.with_name(out.stem + "_partial.pt")

    if a.err_hi is None:
        a.err_hi = 4.0 if a.model.startswith("sac") else 2.0
    if a.sense_dropout is None:
        a.sense_dropout = 0.15 if a.model.startswith("sac") else 0.0
    chans = a.channel.split(",")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg, dev = SysConfig(bits_per_sym=int(math.log2(a.qam))), a.device
    net = build(cfg, a.model, ch=a.ch, sense_dropout=a.sense_dropout, llr_feat=a.llr_feat).to(dev)
    nbin = int((a.snr[1] - a.snr[0]) // 3) + 1
    bin_ema = torch.ones(nbin, device=dev)       # running mean BCE per SNR bin (loss balancing)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, a.steps) / a.steps)))
    print(f"{a.model} / {a.pilots}: {sum(p.numel() for p in net.parameters()) / 1e3:.0f}k params on {dev}"
          f"  (train err 0-{a.err_hi}, sensing dropout {a.sense_dropout})")

    start = 1
    if partial.exists():
        ck = torch.load(partial, map_location=dev)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["step"] + 1
        torch.manual_seed(a.seed + start)
        print(f"resuming from step {start}")

    t0, run = time.time(), 0.0
    for step in range(start, a.steps + 1):
        B = a.batch
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev)
        with torch.no_grad():
            s = simulate(cfg, B, u(*a.snr), u(*a.speed), u(0.0, a.err_hi), a.pilots, device=dev,
                         channel=random.choice(chans), ici=a.ici)
        logits = net(s)
        data = ~s["pilot_mask"]
        per_slot = F.binary_cross_entropy_with_logits(logits[:, data], s["bits"][:, data],
                                                      reduction="none").flatten(1).mean(1)      # [B]
        if a.model.endswith("-da"):     # deep supervision of pass 1 as well
            per_slot = per_slot + F.binary_cross_entropy_with_logits(
                net.aux[:, data], s["bits"][:, data], reduction="none").flatten(1).mean(1)
        if a.loss_balance:
            snr_db = -10 * torch.log10(s["n0"])
            b = ((snr_db - a.snr[0]) // 3).long().clamp(0, nbin - 1)
            with torch.no_grad():
                for k in b.unique():
                    bin_ema[k] = 0.99 * bin_ema[k] + 0.01 * per_slot[b == k].mean() if step > start + 20 \
                        else per_slot[b == k].mean()
                wgt = (1.0 / bin_ema[b].clamp(min=1e-4))
                wgt = (wgt / wgt.mean()).clamp(max=20.0)
            loss = (wgt * per_slot).mean()
        else:
            loss = per_slot.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        lv = per_slot.mean().item()       # unweighted, comparable across runs
        run = 0.98 * run + 0.02 * lv if step > start else lv
        if step % 200 == 0 or step == a.steps:
            print(f"step {step:6d}  loss {run:.4f}  {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0 and step < a.steps:
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, partial)

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": a.model, "pilots": a.pilots, "ch": a.ch, "state": net.state_dict(),
                "llr_feat": a.llr_feat, "loss_balance": a.loss_balance, "snr_range": list(a.snr),
                "speed_range": list(a.speed), "ici": a.ici,
                "steps": a.steps, "final_loss": run, "seed": a.seed, "bits_per_sym": cfg.bits_per_sym,
                "channel": a.channel}, out)
    if partial.exists():
        partial.unlink()
    print("saved", out)


if __name__ == "__main__":
    main()
