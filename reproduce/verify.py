"""Quick reproducibility check (~2 min on a laptop CPU, no GPU).

Re-runs the synthetic-channel evaluation of the one-DMRS-symbol (sparse-c4) receivers at two SNR
points with fresh slots and checks that every receiver's BLER agrees with the published CSV
(results/synthetic/p2_s350_e0_r0.75.csv, 2000 slots per point) within sampling error
(two-proportion z-test, |z| < 3).

    python reproduce/verify.py --ckpt-dir checkpoints
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=root / "checkpoints")
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--snrs", type=float, nargs="+", default=[9, 12])
    a = ap.parse_args()
    ck, res, out = Path(a.ckpt_dir), root / "results/synthetic", root / "runs/verify/p2"
    cmd = [sys.executable, "p3_eval.py", "--ckpt", *(str(ck / f"{n}.pt") for n in
           ("p_nrx_sparse-c4", "p_da_sparse-c4", "p_sada_sparse-c4")),
           "--switch-json", str(res / "switch_sparse-c4.json"), "--dd-json", str(res / "dd_p3.json"),
           "--speeds", "350", "--errs", "0", "--rates", "0.75", "--snrs", *map(str, a.snrs),
           "--slots", str(a.slots), "--batch", "100", "--device", "cpu", "--out", str(out)]
    subprocess.run(cmd, cwd=root, check=True)
    new = pd.read_csv(f"{out}_s350_e0_r0.75.csv").set_index("snr_db")
    ref = pd.read_csv(res / "p2_s350_e0_r0.75.csv").set_index("snr_db")
    n1, n2, ok = a.slots, 2000, True
    print(f"\n{'SNR':>4} {'receiver':28s} {'published':>9} {'re-run':>8} {'z':>6}")
    for snr in a.snrs:
        for col in new.columns:
            p1, p2 = new.loc[snr, col], ref.loc[snr, col]
            p = (p1 * n1 + p2 * n2) / (n1 + n2)
            se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / n1 + 1 / n2))
            z = (p1 - p2) / se if p > 0 else 0.0
            ok &= abs(z) < 3
            print(f"{snr:4.0f} {col:28s} {p2:9.4f} {p1:8.4f} {z:6.2f}{'' if abs(z) < 3 else '  <-- mismatch'}")
    print("\nPASS: re-run agrees with the published results" if ok else "\nFAIL: see mismatches above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
