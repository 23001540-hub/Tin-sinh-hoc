"""Hàm dùng chung cho các thực nghiệm mô phỏng (A5-A8)."""
import time
import tracemalloc
import numpy as np
import pandas as pd
from scipy import stats
from treetools import upgma, wpgma, neighbor_joining, distance_matrix, rf_distance, patristic_matrix
from treetools.cluster import count_negative_lengths
from treetools.newick import postorder
from treetools.simulate import simulate_dataset, coalescent_tree

METHODS = {"UPGMA": upgma, "WPGMA": wpgma, "NJ": neighbor_joining}
CAP = 5.0                                   # khoảng cách JC bị chặn ở 5 khi p >= 0,75 (đếm số cặp bị chặn)


def total_length(root):
    return sum(n.length for n in postorder(root) if n.length is not None)


def one_replicate(n, L, sigma, depth, seed, dists=("jc", "p")):
    """Một lần mô phỏng, trả danh sách hàng kết quả (mỗi phương pháp x mỗi loại khoảng cách một hàng)."""
    d = simulate_dataset(n, L, sigma, depth, seed)
    true_t = d["true_tree"]
    true_len = total_length(true_t)
    rows = []
    for dist in dists:
        names, D, info = distance_matrix(d["aln"], dist, on_saturated="cap", cap=CAP)
        trees = {}
        for m, fn in METHODS.items():
            t = fn(D, names)
            trees[m] = t
            rf, nrf = rf_distance(t, true_t)
            rows.append({"n": n, "L": L, "sigma": sigma, "depth": depth, "seed": seed, "dist": dist, "method": m,
                         "rf": rf, "nrf": nrf, "exact": int(rf == 0), "saturated_pairs": info["saturated_pairs"],
                         "neg_branches": count_negative_lengths(t), "len_rel_err": (total_length(t) - true_len) / true_len})
        for a, b in (("UPGMA", "WPGMA"), ("UPGMA", "NJ"), ("WPGMA", "NJ")):
            rf, nrf = rf_distance(trees[a], trees[b])
            rows.append({"n": n, "L": L, "sigma": sigma, "depth": depth, "seed": seed, "dist": dist, "method": f"{a}~{b}",
                         "rf": rf, "nrf": nrf, "exact": int(rf == 0), "saturated_pairs": info["saturated_pairs"], "neg_branches": 0, "len_rel_err": np.nan})
    return rows


def run_condition(n, L, sigma, depth, reps, base_seed, dists=("jc", "p")):
    rows = []
    for r in range(reps):
        rows.extend(one_replicate(n, L, sigma, depth, base_seed + r, dists))
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def boot_ci(x, rng, B=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def summarize(df, keys, rng):
    """Trung bình nRF (CI bootstrap 95%), độ lệch chuẩn, tỉ lệ khôi phục chính xác (CI Wilson) theo nhóm."""
    out = []
    for k, g in df.groupby(keys):
        x = g["nrf"].to_numpy()
        lo, hi = boot_ci(x, rng)
        ex = int(g["exact"].sum())
        wl, wh = wilson(ex, len(g))
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update({"reps": len(g), "mean_nrf": x.mean(), "ci_lo": lo, "ci_hi": hi, "sd_nrf": x.std(ddof=1) if len(x) > 1 else 0.0,
                    "median_nrf": float(np.median(x)), "exact_rate": ex / len(g), "exact_lo": wl, "exact_hi": wh})
        out.append(row)
    return pd.DataFrame(out)


def paired_compare(df, a, b, keys):
    """So sánh cặp (cùng hạt giống): sai khác nRF (b - a), số thắng/hòa/thua, kiểm định Wilcoxon, CI bootstrap của sai khác."""
    rng = np.random.default_rng(12345)
    rows = []
    for k, g in df.groupby(keys):
        pa = g[g.method == a].set_index("seed")["nrf"]
        pb = g[g.method == b].set_index("seed")["nrf"]
        diff = (pb - pa).dropna().to_numpy()
        nz = diff[diff != 0]
        p = stats.wilcoxon(nz).pvalue if len(nz) >= 1 else 1.0
        lo, hi = boot_ci(diff, rng)
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update({"A": a, "B": b, "mean_diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi,
                    "B_better": int((diff < 0).sum()), "ties": int((diff == 0).sum()), "A_better": int((diff > 0).sum()), "wilcoxon_p": float(p)})
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark(sizes, repeat=3, seed=0):
    """Thời gian chạy (trung vị) và bộ nhớ đỉnh (tracemalloc) của ba thuật toán trên ma trận siêu metric kích thước n."""
    rows = []
    for n in sizes:
        rng = np.random.default_rng(seed + n)
        t = coalescent_tree(n, rng)
        names, P = patristic_matrix(t)
        P = P * (1 + 0.0)                                   # ma trận siêu metric (dữ liệu có cấu trúc thật)
        for m, fn in METHODS.items():
            ts = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                fn(P, names)
                ts.append(time.perf_counter() - t0)
            tracemalloc.start()
            fn(P, names)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            rows.append({"n": n, "method": m, "time_s": float(np.median(ts)), "peak_mb": peak / 1e6, "matrix_mb": P.nbytes / 1e6})
    return pd.DataFrame(rows)


def loglog_slope(x, y):
    sl, ic, r, p, se = stats.linregress(np.log(x), np.log(y))
    return float(sl), float(r ** 2)
