"""Stage 3: build a ray-traced uplink path dataset with Sionna RT (Munich scene).

    python rt_dataset.py --out data/rt_munich.npz --n 20000      # GPU (cuda variant) recommended

The BS is a single-antenna transmitter on a rooftop; many UEs (1.5 m high) are receivers.
By reciprocity the downlink paths are the uplink paths reversed:
  * BS-side angle of the uplink = downlink departure angle (theta_t, phi_t)
  * UE-side direction of the uplink = downlink arrival direction (theta_r, phi_r); the
    Doppler for any UE velocity v is then v . k / lambda with k that unit vector
  * delay and complex gain are unchanged.
UEs with no path (inside buildings, out of reach) are dropped. For every kept UE we store
up to P strongest paths: delay, complex gain (total power normalized to 1), BS-side ULA
angle, UE-side unit direction, interaction depth and the first interaction point (for the
bistatic radar mapping of single-bounce paths).
"""
import argparse
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rt_munich.npz")
    ap.add_argument("--n", type=int, default=20000, help="UE positions to try")
    ap.add_argument("--chunk", type=int, default=2000, help="receivers per ray-tracing call")
    ap.add_argument("--paths", type=int, default=32, help="max paths kept per UE")
    ap.add_argument("--radius", type=float, default=250.0)
    ap.add_argument("--min-dist", type=float, default=30.0)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--diffraction", action="store_true", default=True)
    ap.add_argument("--variant", default=None, help="mitsuba variant (default: cuda if available, else llvm)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import mitsuba as mi
    var = a.variant or ("cuda_ad_mono_polarized" if "cuda_ad_mono_polarized" in mi.variants() else "llvm_ad_mono_polarized")
    try:
        mi.set_variant(var)
    except Exception:
        var = "llvm_ad_mono_polarized"
        mi.set_variant(var)
    import sionna.rt as rt
    from sionna.rt import PlanarArray, Transmitter, Receiver, PathSolver
    print("mitsuba variant:", var)

    fc, c = 3.5e9, 3e8
    bs_pos = np.array([8.5, 21.0, 27.0])
    rng = np.random.default_rng(a.seed)
    P = a.paths
    keep = {k: [] for k in ("ue", "tau", "a", "valid", "u_bs", "k_ue", "depth", "v1", "los")}
    solver = PathSolver()
    t0 = time.time()
    for start in range(0, a.n, a.chunk):
        m = min(a.chunk, a.n - start)
        scene = rt.load_scene(rt.scene.munich)
        scene.frequency = fc
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.add(Transmitter(name="bs", position=mi.Point3f(*[float(x) for x in bs_pos])))
        r = np.sqrt(rng.uniform(a.min_dist ** 2, a.radius ** 2, m))
        ph = rng.uniform(-np.pi / 3, np.pi / 3, m)            # 120-degree sector facing +x
        ue = np.stack([bs_pos[0] + r * np.cos(ph), bs_pos[1] + r * np.sin(ph), np.full(m, 1.5)], -1)
        for i in range(m):
            scene.add(Receiver(name=f"ue{i}", position=mi.Point3f(*[float(x) for x in ue[i]])))
        paths = solver(scene, max_depth=a.depth, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=False, synthetic_array=True,
                       diffraction=a.diffraction, samples_per_src=10 ** 6)
        are, aim = paths.a
        amp = (np.array(are) + 1j * np.array(aim)).reshape(m, -1)                    # [m, Pmax]
        tau = np.array(paths.tau).reshape(m, -1)
        valid = np.array(paths.valid).reshape(m, -1) & (np.abs(amp) > 0)
        th_t, ph_t = np.array(paths.theta_t).reshape(m, -1), np.array(paths.phi_t).reshape(m, -1)
        th_r, ph_r = np.array(paths.theta_r).reshape(m, -1), np.array(paths.phi_r).reshape(m, -1)
        inter = np.array(paths.interactions)                                         # [D, m, 1, Pmax]
        inter = inter.reshape(inter.shape[0], m, -1)
        depth = (inter != 0).sum(0)
        vert = np.array(paths.vertices).reshape(inter.shape[0], m, -1, 3)[0]        # first interaction
        n_ok = 0
        for i in range(m):
            v = np.where(valid[i])[0]
            if v.size == 0:
                continue
            pw = np.abs(amp[i, v]) ** 2
            v = v[np.argsort(-pw)][:P]
            n = v.size
            pad = lambda x, fill=0: np.concatenate([x, np.full((P - n,) + x.shape[1:], fill, dtype=x.dtype)])
            g = amp[i, v] / np.sqrt((np.abs(amp[i, v]) ** 2).sum())
            # BS-side ULA angle: horizontal array, boresight toward the UE area centre (+x of the BS)
            u_bs = np.sin(th_t[i, v]) * np.sin(ph_t[i, v])
            k_ue = np.stack([np.sin(th_r[i, v]) * np.cos(ph_r[i, v]), np.sin(th_r[i, v]) * np.sin(ph_r[i, v]),
                             np.cos(th_r[i, v])], -1)
            keep["ue"].append(ue[i] - bs_pos)
            keep["tau"].append(pad(tau[i, v]))
            keep["a"].append(pad(g.astype(np.complex64)))
            keep["valid"].append(pad(np.ones(n, bool), False))
            keep["u_bs"].append(pad(u_bs))
            keep["k_ue"].append(pad(k_ue))
            keep["depth"].append(pad(depth[i, v]))
            keep["v1"].append(pad(vert[i, v] - bs_pos))
            keep["los"].append(pad(depth[i, v] == 0, False))
            n_ok += 1
        print(f"{start + m}/{a.n}: kept {n_ok}/{m}  total {len(keep['ue'])}  {time.time() - t0:.0f}s", flush=True)
    out = {k: np.stack(v) for k, v in keep.items()}
    out["bs"] = bs_pos
    out["fc"] = fc
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)
    los = out["los"].any(1).mean()
    print(f"saved {a.out}: {len(out['ue'])} UEs, LoS share {los:.2f}, paths/UE {out['valid'].sum(1).mean():.1f}")


if __name__ == "__main__":
    main()
