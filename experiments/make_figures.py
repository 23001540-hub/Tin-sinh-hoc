"""Vẽ hình từ kết quả trong results/. Dùng: python experiments/make_figures.py [--results DIR] [--out DIR]"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from treetools import upgma, wpgma, neighbor_joining, distance_matrix, rf_distance, patristic_matrix
from treetools.newick import preorder, leaf_names
from treetools.simulate import simulate_dataset

COL = {"UPGMA": "#2F6FB5", "WPGMA": "#3F8A4B", "NJ": "#D64545"}
MK = {"UPGMA": "o", "WPGMA": "s", "NJ": "^"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def draw_tree(ax, root, title, color="#1A2332"):
    ys, depth = {}, {id(root): 0.0}
    leaves = [n for n in preorder(root) if n.is_leaf()]
    for k, n in enumerate(leaves):
        ys[id(n)] = k
    for n in preorder(root):
        for c in n.children:
            depth[id(c)] = depth[id(n)] + (c.length or 0.0)
    def yy(n):
        if id(n) in ys:
            return ys[id(n)]
        v = float(np.mean([yy(c) for c in n.children]))
        ys[id(n)] = v
        return v
    yy(root)
    for n in preorder(root):
        if n.children:
            cy = [ys[id(c)] for c in n.children]
            ax.plot([depth[id(n)]] * 2, [min(cy), max(cy)], color=color, lw=1.2)
            for c in n.children:
                ax.plot([depth[id(n)], depth[id(c)]], [ys[id(c)]] * 2, color=color, lw=1.2)
        if n.is_leaf():
            ax.text(depth[id(n)], ys[id(n)], " " + n.name, va="center", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlim(-0.01, max(depth.values()) * 1.35)


def fig_e1(res, out):
    d = pd.read_csv(f"{res}/e1_summary.csv")
    d = d[d.dist == "jc"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for a, (col, ttl) in zip(ax, (("mean_nrf", "RF chuẩn hóa (thấp là tốt)"), ("exact_rate", "Tỉ lệ khôi phục đúng topology"))):
        for k, m in enumerate(["UPGMA", "WPGMA", "NJ"]):
            for s, sg in enumerate([0.0, 1.0]):
                r = d[(d.method == m) & (d.sigma == sg)].iloc[0]
                lo, hi = (r.ci_lo, r.ci_hi) if col == "mean_nrf" else (r.exact_lo, r.exact_hi)
                a.bar(s + (k - 1) * 0.26, r[col], 0.24, color=COL[m], label=m if s == 0 else None, yerr=[[r[col] - lo], [hi - r[col]]], capsize=2, ecolor="#333")
        a.set_xticks([0, 1]); a.set_xticklabels(["đồng hồ đều (σ = 0)", "không đều (σ = 1)"]); a.set_title(ttl)
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_e1_clock_vs_nonclock.png", dpi=170); plt.close(fig)


def fig_sweep(res, out):
    d = pd.read_csv(f"{res}/e3a_sigma_sweep_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for m in COL:
        g = d[d.method == m]
        ax[0].plot(g.sigma, g.mean_nrf, marker=MK[m], color=COL[m], label=m)
        ax[0].fill_between(g.sigma, g.ci_lo, g.ci_hi, color=COL[m], alpha=0.15)
        ax[1].plot(g.sigma, g.exact_rate, marker=MK[m], color=COL[m], label=m)
    ax[0].set_xlabel("mức vi phạm đồng hồ σ"); ax[0].set_ylabel("RF chuẩn hóa"); ax[0].legend(frameon=False)
    ax[1].set_xlabel("mức vi phạm đồng hồ σ"); ax[1].set_ylabel("tỉ lệ khôi phục đúng")
    fig.tight_layout(); fig.savefig(f"{out}/fig_e3a_sigma_sweep.png", dpi=170); plt.close(fig)


def fig_two(res, out, name, xcol, xlabel, fname, logx=False):
    d = pd.read_csv(f"{res}/{name}")
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for a, sg, ttl in zip(ax, (0.0, 1.0), ("đồng hồ đều (σ = 0)", "không đều (σ = 1)")):
        for m in COL:
            g = d[(d.sigma == sg) & (d.method == m)].sort_values(xcol)
            a.plot(g[xcol], g.mean_nrf, marker=MK[m], color=COL[m], label=m)
            a.fill_between(g[xcol], g.ci_lo, g.ci_hi, color=COL[m], alpha=0.15)
        a.set_title(ttl); a.set_xlabel(xlabel)
        if logx:
            a.set_xscale("log"); a.minorticks_off(); a.set_xticks(sorted(d[xcol].unique())); a.set_xticklabels([str(int(v)) for v in sorted(d[xcol].unique())])
    ax[0].set_ylabel("RF chuẩn hóa"); ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/{fname}", dpi=170); plt.close(fig)


def fig_bench(res, out):
    d = pd.read_csv(f"{res}/benchmark_time_memory.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for m in COL:
        g = d[d.method == m]
        ax[0].loglog(g.n, g.time_s, marker=MK[m], color=COL[m], label=m)
        ax[1].loglog(g.n, g.peak_mb, marker=MK[m], color=COL[m], label=m)
    n = np.array([64, 1024.0])
    ax[0].loglog(n, d[(d.method == "NJ") & (d.n == 64)].time_s.iloc[0] * (n / 64) ** 3, "k--", lw=0.8, label="∝ n³")
    ax[1].loglog(n, d[(d.method == "NJ") & (d.n == 64)].peak_mb.iloc[0] * (n / 64) ** 2, "k--", lw=0.8, label="∝ n²")
    ax[0].set_xlabel("số loài n"); ax[0].set_ylabel("thời gian (giây)"); ax[0].legend(frameon=False)
    ax[1].set_xlabel("số loài n"); ax[1].set_ylabel("bộ nhớ đỉnh (MB)"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_benchmark.png", dpi=170); plt.close(fig)


def fig_agree(res, out):
    d = pd.read_csv(f"{res}/e2_topology_agreement.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    pairs = ["UPGMA~WPGMA", "UPGMA~NJ", "WPGMA~NJ"]
    for s, sg in enumerate((0.0, 1.0)):
        v = [d[(d.sigma == sg) & (d.method == p)].same_topology.iloc[0] for p in pairs]
        xs = np.arange(3) + (s - 0.5) * 0.36
        ax.bar(xs, v, 0.34, label=f"σ = {sg:g}", color=("#8FB3AF", "#0B7F7A")[s])
        for x_, v_ in zip(xs, v):
            ax.text(x_, v_ + 0.015, f"{v_:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(pairs); ax.set_ylabel("tỉ lệ cùng topology"); ax.set_ylim(0, 1.08); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_e2_topology_agreement.png", dpi=170); plt.close(fig)


def fig_example(out):
    d = simulate_dataset(8, 1000, 1.0, 0.3, seed=123)
    names, D, _ = distance_matrix(d["aln"], "jc", on_saturated="cap")
    trees = {"Cây thật (σ = 1)": d["true_tree"]}
    for m, fn in (("UPGMA", upgma), ("WPGMA", wpgma), ("NJ", neighbor_joining)):
        t = fn(D, names)
        trees[f"{m}  (nRF = {rf_distance(t, d['true_tree'])[1]:.2f})"] = t
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    for a, (ttl, t) in zip(ax, trees.items()):
        draw_tree(a, t, ttl)
    fig.tight_layout(); fig.savefig(f"{out}/fig_example_trees.png", dpi=170); plt.close(fig)


def fig_hand(out):
    from tests.test_cluster import D_UPGMA, D_NJ, NAMES5
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.8))
    draw_tree(ax[0], upgma(D_UPGMA, NAMES5), "UPGMA (ví dụ tính tay)")
    draw_tree(ax[1], wpgma(D_UPGMA, NAMES5), "WPGMA (cùng ma trận)")
    draw_tree(ax[2], neighbor_joining(D_NJ, NAMES5), "NJ (ma trận cộng tính)")
    fig.tight_layout(); fig.savefig(f"{out}/fig_hand_examples.png", dpi=170); plt.close(fig)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(root, "results"))
    ap.add_argument("--out", default=os.path.join(root, "results", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_e1(a.results, a.out); fig_sweep(a.results, a.out)
    fig_two(a.results, a.out, "e3b_n_sweep_summary.csv", "n", "số loài n", "fig_e3b_n_sweep.png", logx=True)
    fig_two(a.results, a.out, "e3c_L_sweep_summary.csv", "L", "độ dài trình tự L", "fig_e3c_L_sweep.png", logx=True)
    fig_bench(a.results, a.out); fig_agree(a.results, a.out); fig_example(a.out); fig_hand(a.out)
    print("Đã vẽ hình vào", a.out)


if __name__ == "__main__":
    main()
