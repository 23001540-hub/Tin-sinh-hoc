"""Chạy toàn bộ thực nghiệm mô phỏng A5-A8. Dùng: python experiments/run_experiments.py [--quick] [--reps N] [--out DIR]
Mọi kết quả tái lập được nhờ hạt giống cố định (BASE_SEED)."""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.lib_exp import run_condition, summarize, paired_compare, benchmark, loglog_slope   # noqa: E402

BASE_SEED = 20261221
DEPTH = 0.3          # độ dài trung bình từ gốc tới lá (số thay thế kỳ vọng/vị trí)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="chạy nhanh (ít lần lặp) để kiểm tra")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    a = ap.parse_args()
    reps = a.reps or (20 if a.quick else 100)
    reps_base = a.reps or (40 if a.quick else 200)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(777)
    t0 = time.time()
    S = {"config": {"base_seed": BASE_SEED, "depth": DEPTH, "reps_base": reps_base, "reps_sweep": reps, "quick": a.quick, "cap": 5.0}}

    # ---- E1 (A5): đồng hồ đều (sigma=0) và không đều (sigma=1), p và JC ----
    rows = []
    for sigma in (0.0, 1.0):
        rows += run_condition(16, 1000, sigma, DEPTH, reps_base, BASE_SEED + int(sigma * 1000))
    e1 = pd.DataFrame(rows)
    e1.to_csv(f"{a.out}/e1_clock_vs_nonclock_raw.csv", index=False)
    main_df = e1[e1.method.isin(["UPGMA", "WPGMA", "NJ"])]
    s1 = summarize(main_df, ["sigma", "dist", "method"], rng)
    s1.to_csv(f"{a.out}/e1_summary.csv", index=False)
    agree = e1[e1.method.str.contains("~") & (e1.dist == "jc")]
    ag = summarize(agree.assign(nrf=agree["nrf"]), ["sigma", "method"], rng)
    ag["same_topology"] = agree.groupby(["sigma", "method"])["exact"].mean().values
    ag.to_csv(f"{a.out}/e2_topology_agreement.csv", index=False)
    lens = main_df[main_df.dist == "jc"].groupby(["sigma", "method"])[["len_rel_err", "neg_branches", "saturated_pairs"]].agg(["mean", "std"])
    lens.columns = ["_".join(c) for c in lens.columns]
    lens.reset_index().to_csv(f"{a.out}/e2_branch_length_error.csv", index=False)
    print(f"E1 xong ({time.time() - t0:.0f}s)", flush=True)

    # ---- E3a (A7): quét mức vi phạm đồng hồ phân tử ----
    rows = []
    for sigma in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        rows += run_condition(16, 1000, sigma, DEPTH, reps, BASE_SEED + 5000 + int(sigma * 100), dists=("jc",))
    e3a = pd.DataFrame(rows)
    e3a.to_csv(f"{a.out}/e3a_sigma_sweep_raw.csv", index=False)
    m3a = e3a[e3a.method.isin(["UPGMA", "WPGMA", "NJ"])]
    summarize(m3a, ["sigma", "method"], rng).to_csv(f"{a.out}/e3a_sigma_sweep_summary.csv", index=False)
    print(f"E3a xong ({time.time() - t0:.0f}s)", flush=True)

    # ---- E3b: quét số loài n ----
    rows = []
    for sigma in (0.0, 1.0):
        for n in (8, 16, 32, 64):
            rows += run_condition(n, 1000, sigma, DEPTH, reps, BASE_SEED + 9000 + n + int(sigma * 100), dists=("jc",))
    e3b = pd.DataFrame(rows)
    e3b.to_csv(f"{a.out}/e3b_n_sweep_raw.csv", index=False)
    summarize(e3b[e3b.method.isin(["UPGMA", "WPGMA", "NJ"])], ["sigma", "n", "method"], rng).to_csv(f"{a.out}/e3b_n_sweep_summary.csv", index=False)
    print(f"E3b xong ({time.time() - t0:.0f}s)", flush=True)

    # ---- E3c: quét độ dài trình tự L ----
    rows = []
    for sigma in (0.0, 1.0):
        for L in (100, 300, 1000, 3000):
            rows += run_condition(16, L, sigma, DEPTH, reps, BASE_SEED + 13000 + L + int(sigma * 100), dists=("jc",))
    e3c = pd.DataFrame(rows)
    e3c.to_csv(f"{a.out}/e3c_L_sweep_raw.csv", index=False)
    summarize(e3c[e3c.method.isin(["UPGMA", "WPGMA", "NJ"])], ["sigma", "L", "method"], rng).to_csv(f"{a.out}/e3c_L_sweep_summary.csv", index=False)
    print(f"E3c xong ({time.time() - t0:.0f}s)", flush=True)

    # ---- E4 (A8): so sánh cặp, ổn định giữa các lô, điều kiện áp dụng ----
    pc = []
    for df, keys in ((main_df[main_df.dist == "jc"], ["sigma"]), (m3a, ["sigma"])):
        for a_, b_ in (("UPGMA", "NJ"), ("UPGMA", "WPGMA"), ("WPGMA", "NJ")):
            x = paired_compare(df, a_, b_, keys)
            x["source"] = "E1" if df is not m3a else "E3a"
            pc.append(x)
    pd.concat(pc).to_csv(f"{a.out}/e4_paired_comparisons.csv", index=False)
    batches = []
    nb, per = (3, 20) if a.quick else (5, 100)
    for sigma in (0.0, 1.0):
        for b in range(nb):
            r = pd.DataFrame(run_condition(16, 1000, sigma, DEPTH, per, BASE_SEED + 20000 + 1000 * b + int(sigma * 100), dists=("jc",)))
            r = r[r.method.isin(["UPGMA", "WPGMA", "NJ"])]
            g = r.groupby("method").agg(mean_nrf=("nrf", "mean"), exact_rate=("exact", "mean")).reset_index()
            g["sigma"], g["batch"] = sigma, b
            batches.append(g)
    bt = pd.concat(batches)
    bt.to_csv(f"{a.out}/e4_batch_stability.csv", index=False)
    stab = bt.groupby(["sigma", "method"]).agg(batch_mean=("mean_nrf", "mean"), batch_sd=("mean_nrf", "std"), exact_mean=("exact_rate", "mean"), exact_sd=("exact_rate", "std")).reset_index()
    stab.to_csv(f"{a.out}/e4_stability_summary.csv", index=False)
    print(f"E4 xong ({time.time() - t0:.0f}s)", flush=True)

    # ---- Chạy thời gian / bộ nhớ ----
    sizes = (16, 32, 64, 128, 256) if a.quick else (16, 32, 64, 128, 256, 512, 1024)
    bm = benchmark(sizes, repeat=3)
    bm.to_csv(f"{a.out}/benchmark_time_memory.csv", index=False)
    sl = {}
    for m, g in bm.groupby("method"):
        big = g[g.n >= 64]
        sl[m] = {"time_slope": loglog_slope(big.n, big.time_s), "mem_slope": loglog_slope(big.n, big.peak_mb)}
    S["benchmark_slopes"] = sl
    print(f"Benchmark xong ({time.time() - t0:.0f}s)", flush=True)

    S["runtime_total_s"] = time.time() - t0
    json.dump(S, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("Hoàn tất; kết quả trong", a.out)


if __name__ == "__main__":
    main()
