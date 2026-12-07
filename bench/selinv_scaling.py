"""Scaling of the exact local covariance by selected inversion (``local_covariance(g, "selinv")``).

    python bench/selinv_scaling.py                      # standard profile, CPU and CUDA if available
    python bench/selinv_scaling.py --profile quick      # small sizes, a few minutes
    python bench/selinv_scaling.py --devices cpu --powers 2

For structured meshes of the unit square (P1, P2) and cube (P1, P2) and the precisions A^power with
A = -Laplace + kappa^2 (natural boundary conditions), it measures per (space, size, power, device):

- the symbolic analysis (nested dissection, fronts) and the selected inversion's time, the factor's size (float64
  entries of the block matrix's factor, the n^(4/3) of 3D) and its flop estimate, and the peak resident (and device)
  memory;
- the current exact method's time (all columns, n_free applications of Sigma): measured while it is cheap, else
  extrapolated from 128 columns spread over the dofs, after the sampler's set-up (marked "~");
- the agreement: the largest relative difference of the entries to the exact method's (all of them where it was
  run, else those in the 128 columns), and the L2 trace against XNysTrace (60 probes) in units of its standard
  error.

Every case runs in its own process with a time limit; a case that fails or times out ends its series.
Results: results/runs/<host>_<date>_selinv/ (results.jsonl, report.md).
"""

import argparse
import json
import os
import resource
import socket
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KAPPA2 = 25.0
EXACT_LIMIT = 6000  # free dofs up to which the exact (all columns) method is run in full
CHECK_COLUMNS = 128  # beyond: columns of Sigma computed, for the time (extrapolated) and an exact check
# cells per direction
PROFILES = {
    "quick": {"sizes": {"2D-P1": [32, 64], "3D-P1": [8, 12]}, "timeout": 900},
    "standard": {"sizes": {"2D-P1": [64, 128, 256, 512], "2D-P2": [32, 64, 128, 256], "3D-P1": [8, 16, 24, 32],
                           "3D-P2": [4, 8, 12, 16]}, "timeout": 3600},
    "full": {"sizes": {"2D-P1": [64, 128, 256, 512, 1024], "2D-P2": [32, 64, 128, 256, 512],
                       "3D-P1": [8, 16, 24, 32, 40, 48], "3D-P2": [4, 8, 12, 16, 20, 24]}, "timeout": 7200},
}
POWERS = (1, 2)


# ------------------------------------------------------------------ worker


def run_case(case):
    import torch  # noqa: F401, I001  (before NGSolve)
    import ngsolve as ngs
    import numpy as np
    from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh

    import ngsrng
    from ngsrng.covariance import as_covariance, local_covariance

    dim, order = int(case["space"][0]), int(case["space"][-1])
    n = case["n"]
    mesh = MakeStructured2DMesh(quads=False, nx=n, ny=n) if dim == 2 else \
        MakeStructured3DMesh(hexes=False, nx=n, ny=n, nz=n)
    fes = ngs.H1(mesh, order=order)
    dev = case["device"]
    g = ngsrng.Gaussian(fes, ngsrng.matern(KAPPA2**0.5, case["power"]), dtype="float64", device=dev)
    src = as_covariance(g)
    rec = {"ndof": fes.ndof, "nfree": g.space.nfree}
    t = time.perf_counter()
    sc = src.sparse
    sym = sc.symbolic
    rec.update(symbolic_s=time.perf_counter() - t, factor_entries=sc.factor_entries(), flops=sc.flops(),
               fronts=sym.nodes)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    lc = local_covariance(g, "selinv")
    rec["selinv_s"] = time.perf_counter() - t
    if dev == "cuda":
        rec["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    nf = g.space.nfree
    if nf <= EXACT_LIMIT:
        t = time.perf_counter()
        ex = local_covariance(g, "exact")
        rec["exact_s"], rec["exact_estimated"] = time.perf_counter() - t, False
        rec["max_rel_diff"] = float(np.abs(lc.pattern - ex.pattern).max() / np.abs(ex.pattern).max())
    else:  # CHECK_COLUMNS columns of Sigma, spread over the dofs: the time extrapolated, the entries compared
        j = np.sort(np.random.default_rng(0).choice(nf, CHECK_COLUMNS, replace=False))
        cols = np.zeros((nf, CHECK_COLUMNS))
        cols[j, np.arange(CHECK_COLUMNS)] = 1.0

        def sigma(y):
            return src.tsigma(torch.from_numpy(y).to(src.device)) if src.device is not None else src.sigma(y)

        t = time.perf_counter()
        sigma(cols[:, :1])  # the sampler's set-up (paid once by the exact method too), with one column
        setup = time.perf_counter() - t
        t = time.perf_counter()
        sig = sigma(cols)
        rec["exact_s"], rec["exact_estimated"] = setup + (time.perf_counter() - t) * nf / CHECK_COLUMNS, True
        sig = sig.cpu().numpy() if isinstance(sig, torch.Tensor) else np.asarray(sig)
        sub = lc.pattern.tocsc()[:, j].tocoo()  # the selected inversion's entries in these columns
        ref = sig[sub.row, sub.col]
        rec["max_rel_diff"] = float(np.abs(sub.data - ref).max() / np.abs(ref).max())
    value, _ = lc.trace()
    est = ngsrng.covariance_trace(g, "xnystrace", probes=60, seed=1)
    rec.update(trace=value, xnys=est.value, xnys_sigmas=abs(est.value - value) / est.stderr,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    return rec


# ------------------------------------------------------------------ driver


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="standard", choices=list(PROFILES))
    ap.add_argument("--devices", nargs="+", default=None, help="subset of: cpu cuda (default: all available)")
    ap.add_argument("--powers", type=lambda s: [int(v) for v in s.split(",")], default=list(POWERS))
    ap.add_argument("--out-dir", default=None, help="run directory (default: results/runs/<host>_<date>_selinv)")
    ap.add_argument("--report", default=None, help="only rebuild report.md of this run directory")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        rec = run_case(json.loads(args.worker))
        print("RESULT " + json.dumps(rec), flush=True)
        return
    if args.report:
        report(args.report)
        return
    import torch

    prof = PROFILES[args.profile]
    devices = args.devices or (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = args.out_dir or os.path.join(ROOT, "results", "runs", f"{socket.gethostname()}_{stamp}_selinv")
    os.makedirs(run_dir, exist_ok=True)
    out_path = os.path.join(run_dir, "results.jsonl")
    done = set()
    if os.path.exists(out_path):  # resume: skip finished cases
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["space"], r["n"], r["power"], r["device"]))
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump({"profile": args.profile, "devices": devices, "powers": args.powers, **prof}, fh, indent=1)
    for space, sizes in prof["sizes"].items():
        for power in args.powers:
            for device in devices:
                for n in sizes:
                    key = (space, n, power, device)
                    if key in done:
                        continue
                    case = {"space": space, "n": n, "power": power, "device": device}
                    rec = {**case, "time": datetime.now().isoformat(timespec="seconds")}
                    t0 = time.perf_counter()
                    try:
                        proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(case)],
                                              capture_output=True, text=True, timeout=prof["timeout"])
                        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
                        if proc.returncode == 0 and lines:
                            rec.update(json.loads(lines[-1][7:]), status="ok")
                        else:
                            err = (proc.stderr.strip().splitlines() or ["no output"])[-1]
                            rec.update(status="memory" if "MemoryError" in proc.stderr else "error",
                                       returncode=proc.returncode, error=err[:300])
                    except subprocess.TimeoutExpired:
                        rec.update(status="timeout")
                    rec["wall_s"] = time.perf_counter() - t0
                    with open(out_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    msg = (f"nfree {rec['nfree']}, factor {rec['factor_entries']:.2e}, selinv {rec['selinv_s']:.2f} s, "
                           f"exact {'~' if rec['exact_estimated'] else ''}{rec['exact_s']:.1f} s"
                           if rec["status"] == "ok" else f"{rec['status']}: {rec.get('error', '')}")
                    print(f"[{datetime.now():%H:%M:%S}] {space} n={n} power={power} {device}: {msg}", flush=True)
                    if rec["status"] != "ok":
                        break  # larger sizes of this series would fail too
    report(run_dir)


def report(run_dir):
    recs = [json.loads(line) for line in open(os.path.join(run_dir, "results.jsonl"))]
    head = ("| space | n | n_free | power | device | factor entries | entries / n^(4/3) | fronts | symbolic s | "
            "selinv s | exact s | exact / selinv | max rel. diff | trace vs XNysTrace (sigmas) | peak RSS GB | "
            "GPU peak GB |")
    lines = [f"# Selected inversion scaling: {os.path.basename(os.path.abspath(run_dir))}\n",
             "selinv s: the numeric factorisation and selected inversion (after the symbolic analysis, which is "
             "cached per mesh and form); exact s: all columns (n_free applications of Sigma), '~' extrapolated from "
             "128 columns; max rel. diff: of the entries, to all columns where they were computed, else to those 128 "
             "columns. Factor entries: float64 values of the block matrix's factor.\n", head,
             "|" + "---|" * (head.count("|") - 1)]
    for r in sorted(recs, key=lambda r: (r["space"], r["power"], r["device"], r["n"])):
        if r["status"] != "ok":
            lines.append(f"| {r['space']} | {r['n']} | | {r['power']} | {r['device']} | {r['status']} |" + " |" * 10)
            continue
        diff = f"{r['max_rel_diff']:.1e}" if "max_rel_diff" in r else ""
        lines.append(
            f"| {r['space']} | {r['n']} | {r['nfree']} | {r['power']} | {r['device']} | {r['factor_entries']:.2e} | "
            f"{r['factor_entries'] / r['nfree'] ** (4 / 3):.1f} | {r['fronts']} | {r['symbolic_s']:.2f} | "
            f"{r['selinv_s']:.2f} | {'~' if r['exact_estimated'] else ''}{r['exact_s']:.1f} | "
            f"{r['exact_s'] / r['selinv_s']:.0f} | {diff} | {r['xnys_sigmas']:.1f} | {r['peak_rss_gb']:.2f} | "
            f"{r.get('gpu_peak_gb', 0.0):.2f} |")
    path = os.path.join(run_dir, "report.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
