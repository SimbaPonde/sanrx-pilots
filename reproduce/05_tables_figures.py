"""Rebuild every table and figure of the paper from the evaluation CSVs.

    python reproduce/05_tables_figures.py                      # from the shipped results/
    python reproduce/05_tables_figures.py --synthetic runs/synthetic --realistic runs/realistic

Writes to reproduce/out/: table_required_snr.{csv,tex}, table_realistic.{csv,tex},
fig_bler.pdf, fig_goodput.pdf, fig_overhead_vs_goodput.pdf, and prints the numbers quoted in the text.
No GPU needed.
"""
import argparse
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RX = {"LS+DD": ("#f2a600", "v", "-"), "Sensing-LMMSE": ("#00b894", "D", "-"), "NRx": ("#6a4ce2", "^", "-"),
      "DA-NRx": ("#257de0", "o", "-"), "SA-DA-NRx": ("#f47230", "s", "-"), "Switch": ("#ec4647", "P", "-"),
      "Perfect CSI": ("#8a8a8a", None, "--")}
PAT_ORDER = ["sparse-c4", "sparse-c2", "mid-c2", "dense-c2"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
                     "legend.frameon": False})


def req_snr(snr, bler, target=1e-2):
    """First SNR where BLER drops to target, by linear interpolation of log10 BLER. NaN if never."""
    for i in range(1, len(snr)):
        b0, b1 = bler[i - 1], bler[i]
        if b0 > target >= b1:
            l0, l1 = math.log10(max(b0, 1e-6)), math.log10(max(b1, 1e-6))
            return snr[i - 1] + (math.log10(target) - l0) / (l1 - l0) * (snr[i] - snr[i - 1])
    return float("nan") if bler[0] > target else snr[0]


def bler_csv(d, err, rate):
    return pd.read_csv(Path(d) / f"p2_s350_e{err:g}_r{rate:g}.csv").set_index("snr_db")


def synthetic(d, out):
    rows = [("Perfect CSI", "1 (c4)", "sparse-c4|Perfect CSI", 0), ("Tuned DD", "4", "dense-c2|LS+DD", 0),
            ("Tuned DD", "2", "mid-c2|LS+DD", 0), ("Tuned DD", "1 (c4)", "sparse-c4|LS+DD", 0),
            ("NRx", "4", "dense-c2|NRx", 0), ("NRx", "2", "mid-c2|NRx", 0), ("NRx", "1 (c4)", "sparse-c4|NRx", 0),
            ("DA-NRx", "4", "dense-c2|DA-NRx", 0), ("DA-NRx", "2", "mid-c2|DA-NRx", 0),
            ("DA-NRx", "1 (c4)", "sparse-c4|DA-NRx", 0)] + \
           [(f"Switch, s={e:g}" if e else "Switch, oracle (s=0)", "1 (c4)", "sparse-c4|Switch", e) for e in (0, 0.5, 1, 2)] + \
           [(f"Sensing-LMMSE, s={e:g}" if e else "Sensing-LMMSE, oracle", "1 (c4)", "sparse-c4|Sensing-LMMSE", e) for e in (0, 0.5)]
    tab = []
    for name, dmrs, col, e in rows:
        r = {"Receiver": name, "DMRS": dmrs}
        for rate in (0.75, 0.9):
            b = bler_csv(d, e, rate)
            r[f"rate {rate:g}"] = req_snr(list(b.index), list(b[col]))
            r[f"floor {rate:g}"] = b.loc[b.index >= 18, col].mean()       # BLER pooled over 18-30 dB
        tab.append(r)
    t = pd.DataFrame(tab)
    t.to_csv(out / "table_required_snr.csv", index=False, float_format="%.4g")
    f = lambda v: "--" if np.isnan(v) else f"{v:.1f}"
    with open(out / "table_required_snr.tex", "w") as fh:
        for r in tab:
            nm = r["Receiver"].replace("s=0)", "$s=0$)") if "oracle" in r["Receiver"] else r["Receiver"].replace("s=", "$s=") + ("$" if "s=" in r["Receiver"] else "")
            fh.write(f"{nm} & {r['DMRS']} & {f(r['rate 0.75'])} & {f(r['rate 0.9'])} \\\\\n")
        fh.write("\\bottomrule\n")
    print("\nRequired SNR [dB] for BLER 1e-2 and BLER floor (mean over 18-30 dB, 2000 slots per point):")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # goodput envelope per receiver class (best allocation and code rate at each SNR)
    s = pd.read_csv(Path(d) / "p2_summary.csv")
    cls = {"Classical (LS, tuned DD)": ["LS", "LS+DD"], "Neural (NRx, DA-NRx)": ["NRx", "DA-NRx"]}
    env = lambda x, rx: x[x.receiver.isin(rx)].groupby("snr").goodput.max()
    g0 = s[s.err == 0]
    c, n = env(g0, cls["Classical (LS, tuned DD)"]), env(g0, cls["Neural (NRx, DA-NRx)"])
    print("\nGoodput envelope, neural vs classical:", ((n / c - 1) * 100).round(1).to_dict())
    for e in (0, 1, 2):
        sw = env(s[s.err == e], ["Switch"])
        print(f"Switch s={e} vs neural [%]:", ((sw / n - 1) * 100).round(1).to_dict())

    # Fig: BLER at rate 9/10
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    b0 = bler_csv(d, 0, 0.9)
    curves = [("Perfect CSI", "sparse-c4|Perfect CSI", b0, RX["Perfect CSI"], "Perfect CSI, 1 sym."),
              ("LS+DD", "dense-c2|LS+DD", b0, RX["LS+DD"], "Tuned DD, 4 sym."),
              ("NRx", "dense-c2|NRx", b0, RX["NRx"], "NRx, 4 sym."),
              ("DA-NRx", "sparse-c4|DA-NRx", b0, RX["DA-NRx"], "DA-NRx, 1 sym.")]
    for name, col, b, (c_, m, ls), lab in curves:
        ax.semilogy(b.index, b[col].clip(lower=1e-4), color=c_, marker=m, ls=ls, ms=4, lw=1.6, label=lab)
    for e, a in zip((0, 0.5, 1, 2), (1.0, 0.75, 0.5, 0.3)):
        b = bler_csv(d, e, 0.9)
        ax.semilogy(b.index, b["sparse-c4|Switch"].clip(lower=1e-4), color=RX["Switch"][0], marker="P", ms=4,
                    lw=1.6, alpha=a, label=f"Switch, 1 sym., s={e:g}")
    ax.axhline(1e-2, color="#bbb", lw=0.8, ls=":")
    ax.set_ylim(1e-4, 1.2); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BLER")
    ax.legend(fontsize=6.5, ncol=1, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "fig_bler.pdf", bbox_inches="tight"); plt.close(fig)

    # Fig: goodput envelopes
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    p = env(g0, ["Perfect CSI"])
    ax.plot(p.index, p / 1e3, color="#8a8a8a", ls="--", lw=1.4, label="Perfect CSI")
    ax.plot(c.index, c / 1e3, color=RX["LS+DD"][0], marker="v", ms=4, lw=1.6, label="Classical (LS, tuned DD)")
    ax.plot(n.index, n / 1e3, color=RX["DA-NRx"][0], marker="o", ms=4, lw=1.6, label="Neural (NRx, DA-NRx)")
    for e, a in zip((0, 1, 2), (1.0, 0.6, 0.35)):
        sw = env(s[s.err == e], ["Switch"])
        ax.plot(sw.index, sw / 1e3, color=RX["Switch"][0], marker="P", ms=4, lw=1.6, alpha=a, label=f"Switch, s={e:g}")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Goodput (kbit per slot)")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "fig_goodput.pdf", bbox_inches="tight"); plt.close(fig)


def realistic(d, out):
    D = pd.concat([pd.read_csv(f).assign(scen=Path(f).name.replace("_summary.csv", ""))
                   for f in glob.glob(str(Path(d) / "*_summary.csv"))])
    D = D[(D.snr >= 0) & (D.snr <= 30)]
    g = D.groupby(["scen", "err", "receiver", "pattern", "snr"]).goodput.max().reset_index()
    m = g.groupby(["scen", "err", "receiver", "pattern"]).goodput.mean()
    v = lambda s, e, r, p: m.get((s, e, r, p), float("nan")) / 1000
    chans = [("CDL-A", "cdl-a", [("oracle paths ($s=0$)", "synth", 0), ("synthetic $s=1$", "synth", 1),
                                 ("100~MHz, 10~dB", "wide", 10), ("100~MHz, 30~dB", "wide", 30), ("in-band, 30~dB", "inband", 30)]),
             ("CDL-D", "cdl-d", [("oracle paths ($s=0$)", "synth", 0), ("synthetic $s=1$", "synth", 1),
                                 ("100~MHz, 10~dB", "wide", 10), ("100~MHz, 30~dB", "wide", 30), ("in-band, 30~dB", "inband", 30)]),
             ("RT LoS", "rt-los", [("oracle paths ($s=0$)", "synth", 0), ("bistatic, 30~dB", "bi", 30), ("bistatic + tracking", "bitrk", 30)]),
             ("RT NLoS", "rt-nlos", [("oracle paths ($s=0$)", "synth", 0), ("bistatic, 30~dB", "bi", 30), ("bistatic + tracking", "bitrk", 30)])]
    cols = [("LS+DD", "mid-c2"), ("Sensing-LMMSE", "mid-c2"), ("NRx", "sparse-c4"), ("DA-NRx", "mid-c2"),
            ("DA-NRx", "sparse-c4"), ("Switch", "mid-c2"), ("Switch", "sparse-c4"), ("Perfect CSI", "sparse-c4")]
    fixed = {0, 2, 3, 4, 7}                     # receivers that do not use the radar: listed once per channel
    tex, csv = [], []
    for name, pre, modes in chans:
        for i, (lab, mode, e) in enumerate(modes):
            s = f"{pre}_{mode}"
            vals = [v(s, e, r, p) for r, p in cols]
            csv.append([name, lab] + vals)
            cells = ["" if (i and j in fixed) else f"{x:.2f}" for j, x in enumerate(vals)]
            tex.append(" & ".join([name if i == 0 else "", lab] + cells) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    (out / "table_realistic.tex").write_text("\n".join(tex) + "\n")
    pd.DataFrame(csv, columns=["channel", "sensing"] + [f"{r}, {p}" for r, p in cols]).to_csv(
        out / "table_realistic.csv", index=False, float_format="%.4f")
    print("\nRealistic channels, mean goodput 0-30 dB [kbit/slot]: see table_realistic.csv")
    print("\nSwitch vs DA-NRx, one comb-4 DMRS symbol, at 6 and 30 dB:")
    for s, e in [("cdl-a_synth", 0), ("cdl-a_wide", 30), ("cdl-a_inband", 30), ("cdl-d_wide", 30),
                 ("rt-los_bi", 30), ("rt-nlos_bi", 30), ("rt-nlos_bitrk", 30)]:
        for snr in (6, 30):
            x = g[(g.scen == s) & (g.err == e) & (g.snr == snr) & (g.pattern == "sparse-c4")].set_index("receiver").goodput
            print(f"  {s:14s} radar {e:>4g}  {snr:2d} dB  {100 * (x['Switch'] / x['DA-NRx'] - 1):+5.1f}%")

    # Fig: goodput vs DMRS overhead
    scens = [("cdl-a_inband", 30, "CDL-A, in-band radar"), ("cdl-d_inband", 30, "CDL-D, in-band radar"),
             ("rt-los_bi", 30, "Ray-traced LoS, bistatic radar"), ("rt-nlos_bi", 30, "Ray-traced NLoS, bistatic radar")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8)); axes = axes.ravel()
    for ax, (sc, e, lab) in zip(axes, scens):
        x = g[(g.scen == sc) & (g.err == e)].groupby(["receiver", "pattern"]).goodput.mean().reset_index()
        for rx, (c_, mk, ls) in RX.items():
            r = x[x.receiver == rx].set_index("pattern").reindex(PAT_ORDER).dropna()
            if len(r):
                ax.plot([PAT_ORDER.index(p) for p in r.index], r.goodput / 1e3, color=c_, marker=mk, ls=ls, ms=4.5,
                        lw=1.6, label=rx)
        ax.set_xticks(range(4)); ax.set_xticklabels(["1.8%\n1 sym, c4", "3.6%\n1 sym", "7.1%\n2 sym", "14.3%\n4 sym"], fontsize=7)
        ax.set_title(lab, fontsize=8.5, loc="left")
    for ax in axes[::2]: ax.set_ylabel("Mean goodput 0-30 dB\n(kbit per slot)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "fig_overhead_vs_goodput.pdf", bbox_inches="tight"); plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=root / "results/synthetic")
    ap.add_argument("--realistic", default=root / "results/realistic")
    ap.add_argument("--out", default=root / "reproduce/out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    synthetic(a.synthetic, out)
    realistic(a.realistic, out)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
