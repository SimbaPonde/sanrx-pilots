"""BER vs SNR for all receivers at one speed and one sensing-error level.

    python evaluate.py --ckpt ckpt/nrx_sparse.pt ckpt/sa_sparse.pt ckpt/nrx_dense.pt \
        --speed 60 --err 1.0 --out results/speed60_err1

Classical receivers are always included:
  Perfect CSI          MMSE with the true channel (dense-pilot overhead not counted)
  LS dense / sparse    LS at pilots + linear time interpolation, MMSE detection
  Sensing-param sparse radar delay/Doppler/angle + LS-fitted gains (model-based baseline)
Writes <out>.csv and <out>.png (BER and goodput-adjusted view).
Note: uncoded BER is the stage-1 metric; coded BLER with 5G LDPC comes in stage 2.
"""
import argparse
import csv
from pathlib import Path

import torch

from sa_nrx.config import SysConfig
from sa_nrx.link import simulate, ls_interp, sensing_param_estimate, sensing_lmmse_estimate, mmse_detect
from sa_nrx.model import build, LABEL


def qam_from_ckpts(paths, qam=None):
    """bits/symbol: from --qam, else from the checkpoints (all must agree), else 4 (16-QAM)."""
    import math as _m
    nbs = {torch.load(p, map_location="cpu").get("bits_per_sym", 4) for p in paths if p}
    if qam:
        nb = int(_m.log2(qam))
        assert not nbs or nbs == {nb}, f"--qam {qam} disagrees with checkpoints {nbs}"
        return nb
    assert len(nbs) <= 1, f"checkpoints mix modulation orders: {nbs}"
    return nbs.pop() if nbs else 4


def load(cfg, path, dev):
    ck = torch.load(path, map_location=dev)
    net = build(cfg, ck["model"], ch=ck["ch"], llr_feat=ck.get("llr_feat", "clip")).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    name = f"{LABEL[ck['model']]} {ck['pilots']}"
    if ck.get("channel", "geo") != "geo":
        name += " [mix]" if ck["channel"] == "geo,cdl-c,cdl-d" else f" [{ck['channel']}]"   # training channel
    if ck.get("seed", 0):
        name += f" #s{ck['seed']}"          # extra training seeds; sweep_summary averages over them
    return name, ck["pilots"], net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--err", type=float, default=1.0)
    ap.add_argument("--snrs", type=float, nargs="+", default=list(range(-2, 27, 3)))
    ap.add_argument("--slots", type=int, default=2000, help="slots per SNR point")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--switch-tau", type=float, default=2.0,
                    help="Switch receiver: use the sensing model when the radar's reported error < tau, else NRx")
    ap.add_argument("--classical-tau", type=float, default=0.75,
                    help="Classical switch threshold (tune with tune_switch.py --classical)")
    ap.add_argument("--switch-temp", type=float, default=0.0,
                    help="0 = hard switch; >0 = soft: w = sigmoid((tau - reported)/temp) mixes the two LLRs")
    ap.add_argument("--channel", default="geo", help="geo | cdl-a .. cdl-e")
    ap.add_argument("--radar", default=None, choices=[None, "wide", "mid", "inband", "wide-bi", "mid-bi", "inband-bi", "wide-bitrk", "mid-bitrk", "inband-bitrk"],
                    help="physics-based radar preset; then --err is the radar SNR in dB")
    ap.add_argument("--coded", type=float, default=0.0,
                    help="LDPC code rate (e.g. 0.5): report BLER per slot instead of uncoded BER")
    ap.add_argument("--qam", type=int, default=None, choices=[4, 16, 64, 256],
                    help="modulation order (default: from the checkpoints, else 16)")
    ap.add_argument("--rep-mode", default="honest", choices=["honest", "over", "under", "shuffle"],
                    help="radar's reported uncertainty: honest (as simulated), over = overconfident (x0.25), "
                         "under = underconfident (x4), shuffle = uninformative (permuted across slots)")
    ap.add_argument("--extra-switches", action="store_true",
                    help="add the matched classical switch (sensing-LMMSE / NRx fallback), hard switch and oracle switch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg, dev = SysConfig(bits_per_sym=qam_from_ckpts(a.ckpt, a.qam)), a.device
    nets = [load(cfg, p, dev) for p in a.ckpt]
    kinds = ["dense"] + [k for k in ("mid", "sparse") if k == "sparse" or any(kk == k for _, kk, _ in nets)]
    names = ["Perfect CSI"] + [f"LS {k}" for k in kinds] + [f"Sensing-param {k}" for k in kinds if k != "dense"] \
        + [f"Sensing-LMMSE {k}" for k in kinds if k != "dense"] \
        + [n for n, _, _ in nets]
    # Switch receiver: per slot, sensing model if the radar says it is accurate enough, else pilot-only NRx.
    # Needs no training; tau = the break-even error scale. Prefers SA-NRx+conf, else SA-NRx.
    pairs = []
    for k in ("mid", "sparse", "dense"):
        sfx = lambda n: n.split(" " + k, 1)[1]      # training-channel tag and seed
        for n_sa, kk, _ in nets:
            if kk != k or not n_sa.startswith("SA-NRx"):
                continue
            # prefer SA-NRx+conf; plain SA-NRx only if no +conf model with the same pilots/seed
            if not n_sa.startswith("SA-NRx+conf") and any(
                    n.startswith("SA-NRx+conf") and q == k and sfx(n) == sfx(n_sa) for n, q, _ in nets):
                continue
            nrx = next((n for n, q, _ in nets if q == k and n.startswith("NRx") and sfx(n) == sfx(n_sa)), None)
            if nrx:
                pairs.append((f"Switch {k}{sfx(n_sa)}", nrx, n_sa))
    names += [p[0] for p in pairs]
    if a.extra_switches:
        names += [f"{p[0]} hard" for p in pairs] + [f"{p[0]} oracle" for p in pairs] \
            + [f"Matched classical switch {p[1].rsplit(' ', 1)[-1] if False else p[0][7:]}" for p in pairs]
    # classical counterpart of the switch: sensing-LMMSE when the radar is confident, else LS
    names += [f"Classical switch {k}" for k in kinds if k != "dense"]
    errs = {n: [] for n in names}
    codes = {}
    if a.coded:
        from sa_nrx.coding import SlotCode
        from sa_nrx.link import pilot_mask
        codes = {k: SlotCode(cfg, pilot_mask(cfg, k, dev), rate=a.coded, device=dev) for k in kinds}
        print("LDPC (n, k) per pilot pattern:", {k: (c.n, c.k) for k, c in codes.items()})

    for snr in a.snrs:
        tot = {n: [0, 0] for n in names}
        for i in range(a.slots // a.batch):
            gen = torch.Generator(device=dev).manual_seed(int(1e6 + snr * 1000 + i))   # same slots for every receiver
            B = a.batch
            full = lambda v: torch.full((B,), float(v), device=dev)
            res, info = {}, {}
            for kind in kinds:
                bits = None
                if a.coded:
                    gen.manual_seed(int(5e6 + snr * 1000 + i))
                    info[kind], bits = codes[kind].make_bits(B, gen)
                gen.manual_seed(int(1e6 + snr * 1000 + i))
                res[kind] = simulate(cfg, B, full(snr), full(a.speed), full(a.err), kind, device=dev, gen=gen,
                                     bits=bits, radar=a.radar, channel=a.channel)
                rp = res[kind]["sensed"]["reported"]
                if a.rep_mode == "over":
                    res[kind]["sensed"]["reported"] = rp * 0.25
                elif a.rep_mode == "under":
                    res[kind]["sensed"]["reported"] = rp * 4.0
                elif a.rep_mode == "shuffle":
                    res[kind]["sensed"]["reported"] = rp[torch.randperm(B, generator=gen, device=dev)]
            with torch.no_grad():
                r0 = res["sparse"]
                out = {"Perfect CSI": (r0, mmse_detect(r0["y"], r0["H"], r0["n0"], cfg.bits_per_sym))}
                for k in kinds:
                    r = res[k]
                    out[f"LS {k}"] = (r, mmse_detect(r["y"], ls_interp(cfg, r), r["n0"], cfg.bits_per_sym))
                    if k != "dense":
                        out[f"Sensing-param {k}"] = (r, mmse_detect(r["y"], sensing_param_estimate(cfg, r), r["n0"], cfg.bits_per_sym))
                        out[f"Sensing-LMMSE {k}"] = (r, mmse_detect(r["y"], sensing_lmmse_estimate(cfg, r), r["n0"], cfg.bits_per_sym))
                for n, kind, net in nets:
                    out[n] = (res[kind], net(res[kind]))
                for k in kinds:
                    if k == "dense":
                        continue
                    r = res[k]
                    use = (r["sensed"]["reported"] < a.classical_tau)[:, None, None, None]
                    out[f"Classical switch {k}"] = (r, torch.where(use, out[f"Sensing-LMMSE {k}"][1], out[f"LS {k}"][1]))
                for sw, nrx, sa in pairs:
                    r = out[sa][0]
                    rep = r["sensed"]["reported"]
                    if a.switch_temp > 0:
                        wgt = torch.sigmoid((a.switch_tau - rep) / a.switch_temp)[:, None, None, None]
                    else:
                        wgt = (rep < a.switch_tau).float()[:, None, None, None]
                    out[sw] = (r, wgt * out[sa][1] + (1 - wgt) * out[nrx][1])
                    if a.extra_switches:
                        hard = (rep < a.switch_tau).float()[:, None, None, None]
                        out[f"{sw} hard"] = (r, hard * out[sa][1] + (1 - hard) * out[nrx][1])
                        # oracle: per slot, whichever of the two receivers makes fewer bit errors (upper bound)
                        d = ~r["pilot_mask"]
                        e_sa = ((out[sa][1][:, d] > 0).float() != r["bits"][:, d]).flatten(1).sum(1)
                        e_n = ((out[nrx][1][:, d] > 0).float() != r["bits"][:, d]).flatten(1).sum(1)
                        pick = (e_sa <= e_n).float()[:, None, None, None]
                        out[f"{sw} oracle"] = (r, pick * out[sa][1] + (1 - pick) * out[nrx][1])
                        # matched classical switch: classical sensing-LMMSE when confident, else the SAME NRx fallback
                        k_ = next(k for k in kinds if res[k] is r)
                        use = (rep < a.classical_tau).float()[:, None, None, None]
                        out[f"Matched classical switch {sw[7:]}"] = (r, use * out[f"Sensing-LMMSE {k_}"][1] + (1 - use) * out[nrx][1])
            for n, (s, logit) in out.items():
                if a.coded:
                    kind = next(k for k in kinds if res[k] is s)
                    u_hat = codes[kind].decode(logit)
                    blk = (u_hat != info[kind]).any(1)
                    tot[n][0] += blk.sum().item()
                    tot[n][1] += blk.numel()
                    continue
                d = ~s["pilot_mask"]
                e = ((logit[:, d] > 0).float() != s["bits"][:, d])
                tot[n][0] += e.sum().item()
                tot[n][1] += e.numel()
        for n in names:
            errs[n].append(tot[n][0] / tot[n][1])
        print(f"SNR {snr:5.1f} dB  " + "  ".join(f"{n}: {errs[n][-1]:.2e}" for n in names), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(Path(str(out) + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db"] + names)
        for i, snr in enumerate(a.snrs):
            w.writerow([snr] + [errs[n][i] for n in names])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for n in names:
            style = "-" if "NRx" in n else "--"
            ax.semilogy(a.snrs, [max(v, 1e-4 if a.coded else 1e-6) for v in errs[n]], style, marker="o", ms=3, label=n)
        ax.set_xlabel("SNR [dB]")
        ax.set_ylabel(f"BLER (LDPC rate {a.coded:g})" if a.coded else f"Uncoded BER ({2 ** cfg.bits_per_sym}-QAM)")
        ax.set_title(f"{a.channel.upper()}, {a.speed:.0f} km/h, " + (f"{a.radar} radar, SNR {a.err:g} dB" if a.radar
                                                 else f"sensing error scale {a.err}"))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(str(out) + ".png"), dpi=150)
    except ImportError:
        pass
    print("wrote", Path(str(out) + ".csv"))


if __name__ == "__main__":
    main()
