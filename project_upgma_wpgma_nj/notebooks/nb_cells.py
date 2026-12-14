# -*- coding: utf-8 -*-
CELLS = []
def md(t): CELLS.append(("md", t.strip("\n")))
def code(t, keep=True): CELLS.append(("code" if keep else "code_nooutput", t.strip("\n")))

md("""
# Project MAT3390: So sánh UPGMA, WPGMA và Neighbor-Joining trong tái dựng cây phát sinh loài
**Nhóm:** {điền số nhóm} · **Thành viên:** {điền họ tên, MSSV} · Dạng đề tài: giải bài toán sinh học bằng thuật toán, kết hợp phát triển pipeline.

**Cách chạy:** đặt notebook trong thư mục `notebooks/` của project (cạnh `treetools/`, `tests/`, `experiments/`), rồi chọn `Runtime → Restart session and run all`. Trên Colab: tải thư mục project (zip) lên, giải nén, mở notebook trong thư mục đó.

| Mục | Nội dung | Yêu cầu |
|---|---|---|
| 1 | Cấu hình, nhập thư viện | – |
| 2 | Chuẩn bị dữ liệu: 16S rRNA từ NCBI, làm sạch, gióng hàng nhiều chuỗi | A1 |
| 3 | Khoảng cách p và Jukes–Cantor | A2 |
| 4 | UPGMA, WPGMA, NJ, Newick | A3 |
| 5 | Kiểm thử và đối chiếu (tính tay, biên, scipy, Biopython) | A4 |
| 6 | Mô phỏng tiến hóa có cây thật biết trước | A5 |
| 7 | So sánh cấu trúc, độ chính xác RF, thời gian, bộ nhớ | A6 |
| 8 | Mở rộng: vi phạm đồng hồ phân tử, số loài, độ dài trình tự | A7 |
| 9 | Mở rộng: thống kê sai số, độ ổn định, điều kiện áp dụng | A8 |
""")

md("## 1. Cấu hình")
code('''
import os, sys, json, time, subprocess
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

from treetools import (upgma, wpgma, neighbor_joining, distance_matrix, p_distance, jc69_distance, to_newick, parse_newick,
                       rf_distance, patristic_matrix, PhyloError, __version__)
from treetools.msa import read_fasta, write_fasta, clean_sequences, center_star_msa, trim_alignment
from treetools.ncbi import fetch_16s
from treetools.simulate import simulate_dataset, coalescent_tree, set_depth, randomize_rates, evolve, add_indels
from treetools.newick import leaf_names

OUT = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))      # nơi ghi kết quả thực nghiệm
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
SEED = 20261221
print("treetools", __version__, "| numpy", np.__version__, "| thư mục project:", ROOT)

def show_image(path, width=900):
    try:
        from IPython.display import Image, display
        display(Image(filename=path, width=width))
    except ImportError:
        print("[hình]", path)
''')

md("""
## 2. Chuẩn bị dữ liệu (A1)
Yêu cầu: 8–12 trình tự 16S rRNA từ NCBI, gióng hàng nhiều chuỗi, làm sạch, chuẩn hóa.

**Quy trình:** (1) truy xuất RefSeq 16S rRNA của 10 loài vi khuẩn qua E-utilities, lưu `FASTA` và bảng siêu dữ liệu (accession, ngày truy xuất, truy vấn) để tái lập; (2) chuẩn hóa chữ hoa, U → T, loại chuỗi quá ngắn hoặc nhiều ký tự nhập nhằng; (3) gióng hàng nhiều chuỗi (center-star với Needleman–Wunsch có dải); (4) bỏ cột có > 20% gap.

> **Lưu ý trung thực:** môi trường soạn notebook không có Internet. Ô dưới chạy được ở ba chế độ: `USE_NCBI = True` (tải thật, cần Internet), dùng tệp đã lưu `data/ncbi_16S/16S_raw.fasta`, hoặc chế độ **MOCK** (dữ liệu mô phỏng có chèn/xóa, chỉ để kiểm tra pipeline, **không phải dữ liệu thật**). Kết quả in ra nêu rõ nguồn dữ liệu (`DATA_SOURCE`). Nhóm cần đặt `USE_NCBI = True` và chạy trên máy có Internet để có dữ liệu thật.
""")
code('''
USE_NCBI = False         # True: tải 16S rRNA thật từ NCBI (cần Internet). Đặt email trong biến môi trường nếu NCBI yêu cầu.
ORGANISMS = ["Escherichia coli", "Salmonella enterica", "Pseudomonas aeruginosa", "Vibrio cholerae", "Haemophilus influenzae",
             "Bacillus subtilis", "Staphylococcus aureus", "Streptococcus pneumoniae", "Mycobacterium tuberculosis", "Helicobacter pylori"]
DATA_DIR = os.path.join(ROOT, "data", "ncbi_16S")
RAW_FASTA = os.path.join(DATA_DIR, "16S_raw.fasta")
os.makedirs(DATA_DIR, exist_ok=True)

if USE_NCBI:
    rows = fetch_16s(ORGANISMS)
    ok = [r for r in rows if r["status"] == "OK"]
    raw = {f"{r['accession']}_{r['organism'].split()[0][:4]}{r['organism'].split()[1][:3]}": r["sequence"] for r in ok}
    with open(RAW_FASTA, "w") as f:
        f.write(write_fasta(raw))
    pd.DataFrame([{k: v for k, v in r.items() if k != "sequence"} for r in rows]).to_csv(os.path.join(DATA_DIR, "16S_metadata.tsv"), sep="\\t", index=False)
    DATA_SOURCE = "NCBI (RefSeq 16S rRNA, tải trực tiếp)"
elif os.path.exists(RAW_FASTA):
    raw = read_fasta(open(RAW_FASTA).read())
    DATA_SOURCE = "NCBI (tệp đã lưu " + os.path.relpath(RAW_FASTA, ROOT) + ")"
else:
    rng = np.random.default_rng(SEED)
    d = simulate_dataset(10, 1500, 0.5, 0.25, SEED)                      # 10 'loài', 1500 nt, có thay thế
    raw = {"mock_" + k: add_indels(v, rng, rate=0.004) for k, v in d["aln"].items()}   # thêm chèn/xóa để thử gióng hàng
    DATA_SOURCE = "MOCK: mô phỏng có chèn/xóa, KHÔNG phải dữ liệu thật"

print("NGUỒN DỮ LIỆU:", DATA_SOURCE)
print("Số trình tự thô:", len(raw), "| độ dài:", {k: len(v) for k, v in list(raw.items())[:3]}, "...")
clean, dropped = clean_sequences(raw, min_length=1000)
print("Sau làm sạch:", len(clean), "| bị loại:", dropped)
t0 = time.time()
msa = center_star_msa(clean, band=150)
msa, ncol = trim_alignment(msa, max_gap_fraction=0.2)
print(f"Gióng hàng xong ({time.time() - t0:.1f}s): {len(msa)} chuỗi x {ncol} cột sau khi bỏ cột nhiều gap")
''')

md("## 3. Khoảng cách di truyền (A2)\n$p = \\frac{\\text{số vị trí khác nhau}}{\\text{số vị trí so sánh}}$ và $d_{JC} = -\\frac{3}{4}\\ln\\left(1-\\frac{4}{3}p\\right)$. Gap và ký tự nhập nhằng được xóa theo cặp.")
code('''
# Ví dụ tính tay: ACGT vs ACGA -> p = 1/4, d_JC = -0,75 ln(1 - 1/3) = 0,3041
p, m = p_distance("ACGT", "ACGA")
print("p =", p, "| số vị trí so sánh =", m, "| d_JC =", round(jc69_distance(p), 4))

names, Dp, infop = distance_matrix(msa, "p")
names, Dj, infoj = distance_matrix(msa, "jc", on_saturated="cap")
print("Ma trận khoảng cách", Dj.shape, "| số cặp bão hòa (JC):", infoj["saturated_pairs"], "| số vị trí so sánh tối thiểu:", infoj["min_compared_sites"])
print(pd.DataFrame(Dj, index=names, columns=names).round(3).iloc[:5, :5])
print("Mọi d_JC >= p:", bool((Dj >= Dp - 1e-12).all()))
''')

md("## 4. Ba thuật toán dựng cây (A3)\nUPGMA: $d(k,i\\cup j) = \\frac{n_i d(k,i) + n_j d(k,j)}{n_i+n_j}$; WPGMA: $d(k,i\\cup j) = \\frac{d(k,i)+d(k,j)}{2}$; độ cao nút $h = d_{ij}/2$. NJ: chọn cặp có $Q_{ij} = (n-2)d_{ij} - r_i - r_j$ nhỏ nhất, $\\delta_i = \\frac{d_{ij}}{2} + \\frac{r_i - r_j}{2(n-2)}$.")
code('''
trees = {"UPGMA": upgma(Dj, names), "WPGMA": wpgma(Dj, names), "NJ": neighbor_joining(Dj, names)}
os.makedirs(os.path.join(OUT, "newick"), exist_ok=True)
for m, t in trees.items():
    nwk = to_newick(t)
    open(os.path.join(OUT, "newick", f"data_{m}.nwk"), "w").write(nwk + "\\n")
    print(f"{m:6s}", nwk[:150] + ("..." if len(nwk) > 150 else ""))
print()
for a, b in (("UPGMA", "WPGMA"), ("UPGMA", "NJ"), ("WPGMA", "NJ")):
    rf, nrf = rf_distance(trees[a], trees[b])
    print(f"RF({a}, {b}) = {rf}  (chuẩn hóa {nrf:.2f})")
''')

md("### Chạy tay có ghi vết (ví dụ kinh điển 5 taxon)")
code('''
D5 = np.array([[0,17,21,31,23],[17,0,30,34,21],[21,30,0,28,39],[31,34,28,0,43],[23,21,39,43,0]], float)
n5 = list("abcde")
for name, fn in (("UPGMA", upgma), ("WPGMA", wpgma)):
    root, log = fn(D5, n5, trace=True)
    print(f"--- {name}")
    for s in log:
        print(f"  bước {s['bước']}: gộp {s['gộp'][0]} và {s['gộp'][1]}  d = {s['d']:.2f}  h = {s['độ cao h']:.2f}")
    print("  Newick:", to_newick(root, ndigits=3))
D_add = np.array([[0,5,9,9,8],[5,0,10,10,9],[9,10,0,8,7],[9,10,8,0,3],[8,9,7,3,0]], float)
root, log = neighbor_joining(D_add, n5, trace=True)
print("--- NJ (ma trận cộng tính)")
for s in log:
    print(f"  bước {s['bước']}: gộp {s['gộp'][0]} và {s['gộp'][1]}  Q_min = {s['Q min']:.2f}  d_i = {s['d_i']:.2f}  d_j = {s['d_j']:.2f}")
print("  Newick:", to_newick(root, ndigits=3))
print("  Khoảng cách theo cây khớp ma trận gốc:", bool(np.allclose(patristic_matrix(root, n5)[1], D_add)))
''')

md("## 5. Kiểm thử và đối chiếu (A4)")
code('''
res = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=ROOT, capture_output=True, text=True)
tail = (res.stderr or res.stdout).strip().splitlines()
print("\\n".join(tail[-4:]))
assert res.returncode == 0, "có test không đạt"
''')
code('''
# Đối chiếu độc lập 1: scipy (liên kết 'average' = UPGMA, 'weighted' = WPGMA) trên ma trận ngẫu nhiên
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
rng = np.random.default_rng(3)
A = rng.uniform(1, 10, (10, 10)); Dr = (A + A.T) / 2; np.fill_diagonal(Dr, 0)
nm = [f"s{i}" for i in range(10)]
for fn, method in ((upgma, "average"), (wpgma, "weighted")):
    Z = linkage(squareform(Dr, checks=False), method=method)
    t = fn(Dr, nm)
    _, P = patristic_matrix(t, nm)
    print(f"{fn.__name__}: độ cao gốc của nhóm = {P.max() / 2:.6f} | scipy = {Z[-1, 2] / 2:.6f}")
''')
code('''
# Đối chiếu độc lập 2: Biopython DistanceTreeConstructor (UPGMA, NJ). WPGMA không có trong Biopython.
# Chạy ô này trên máy có Biopython (pip install biopython); ghi kết quả vào báo cáo, không tự chỉnh cho khớp.
try:
    from io import StringIO
    from Bio import Phylo
    from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
    import Bio
    print("Biopython", Bio.__version__)
    def bp_matrix(D, names):
        return DistanceMatrix(list(names), [[float(D[i, j]) for j in range(i + 1)] for i in range(len(names))])
    def bp_to_ours(tree):
        s = StringIO(); Phylo.write(tree, s, "newick"); return parse_newick(s.getvalue().strip())
    cons = DistanceTreeConstructor()
    for label, D_, nm_ in (("ma trận tính tay UPGMA", D5, n5), ("ma trận cộng tính NJ", D_add, n5), ("dữ liệu của nhóm", Dj, names)):
        dm = bp_matrix(D_, nm_)
        for m, bp_tree, ours in (("UPGMA", cons.upgma(dm), upgma(D_, nm_)), ("NJ", cons.nj(dm), neighbor_joining(D_, nm_))):
            t = bp_to_ours(bp_tree)
            rf = rf_distance(t, ours)[0]
            P1 = patristic_matrix(t, nm_)[1]; P2 = patristic_matrix(ours, nm_)[1]
            print(f"{label:28s} {m:5s} RF(Biopython, nhóm) = {rf} | sai lệch lớn nhất của khoảng cách theo cây = {np.abs(P1 - P2).max():.2e}")
except ImportError:
    print("Chưa cài Biopython: chạy `pip install biopython` rồi chạy lại ô này.")
''', keep=False)

md("## 6. Mô phỏng dữ liệu tiến hóa có cây thật biết trước (A5)\nCây thật: cây coalescent ultrametric (có đồng hồ phân tử); để vi phạm đồng hồ, độ dài mỗi nhánh được nhân hệ số lognormal trung bình 1 với độ lệch chuẩn $\\sigma$ ($\\sigma=0$: đồng hồ đều). Trình tự tiến hóa theo JC69. Một lần mô phỏng minh họa ($n=8$, $L=1000$, $\\sigma=1$):")
code('''
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import importlib
mf = importlib.import_module("experiments.make_figures")
FIG = os.path.join(OUT, "figures")
mf.fig_example(FIG)
mf.fig_hand(FIG)
d = simulate_dataset(8, 1000, 1.0, 0.3, seed=123)
nm8, D8, _ = distance_matrix(d["aln"], "jc", on_saturated="cap")
for m, fn in (("UPGMA", upgma), ("WPGMA", wpgma), ("NJ", neighbor_joining)):
    print(f"{m:6s} nRF so với cây thật = {rf_distance(fn(D8, nm8), d['true_tree'])[1]:.2f}")
show_image(os.path.join(FIG, "fig_example_trees.png"), 1000)
''')

md("## 7. So sánh cấu trúc, độ chính xác, thời gian và bộ nhớ (A6)\nĐộ chính xác: khoảng cách Robinson–Foulds giữa cây tái dựng và cây thật, **quy về topology không gốc**, chuẩn hóa bởi $2(n-3)$. Thực nghiệm cố định: $n=16$, $L=1000$, độ sâu 0,3 thay thế/vị trí, 200 lần lặp mỗi điều kiện (hạt giống cố định).")
code('''
RERUN = True       # True: chạy lại toàn bộ thực nghiệm (khoảng 1-2 phút). False: đọc kết quả đã lưu trong thư mục OUT.
if RERUN:
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_experiments.py"), "--out", OUT], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-400:] if r.returncode == 0 else r.stderr[-1500:])
    assert r.returncode == 0
    print(f"Thực nghiệm xong sau {time.time() - t0:.0f}s")
subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "make_figures.py"), "--results", OUT, "--out", FIG], cwd=ROOT, check=True)
e1 = pd.read_csv(os.path.join(OUT, "e1_summary.csv"))
print("E1: đồng hồ đều (sigma = 0) và không đều (sigma = 1)")
print(e1[e1.dist == "jc"][["sigma", "method", "reps", "mean_nrf", "ci_lo", "ci_hi", "exact_rate"]].round(3).to_string(index=False))
show_image(os.path.join(FIG, "fig_e1_clock_vs_nonclock.png"), 800)
''')
code('''
print("Mức đồng nhất topology giữa các phương pháp (JC):")
ag = pd.read_csv(os.path.join(OUT, "e2_topology_agreement.csv"))
print(ag[["sigma", "method", "mean_nrf", "same_topology"]].round(3).to_string(index=False))
print("\\nSai số độ dài cây và số nhánh âm (JC):")
print(pd.read_csv(os.path.join(OUT, "e2_branch_length_error.csv")).round(3).to_string(index=False))
show_image(os.path.join(FIG, "fig_e2_topology_agreement.png"), 600)
''')
code('''
bm = pd.read_csv(os.path.join(OUT, "benchmark_time_memory.csv"))
print(bm.pivot(index="n", columns="method", values="time_s").round(4).rename_axis("n").add_prefix("thời gian (s) "))
print(bm.pivot(index="n", columns="method", values="peak_mb").round(2).add_prefix("bộ nhớ đỉnh (MB) "))
print("Độ dốc log-log (n >= 64):", json.load(open(os.path.join(OUT, "summary.json")))["benchmark_slopes"])
show_image(os.path.join(FIG, "fig_benchmark.png"), 800)
''')

md("## 8. Mở rộng: vi phạm đồng hồ phân tử, số loài, độ dài trình tự (A7)")
code('''
s3a = pd.read_csv(os.path.join(OUT, "e3a_sigma_sweep_summary.csv"))
print(s3a.pivot(index="sigma", columns="method", values="mean_nrf").round(3).add_prefix("nRF trung bình "))
print(s3a.pivot(index="sigma", columns="method", values="exact_rate").round(3).add_prefix("khôi phục đúng "))
show_image(os.path.join(FIG, "fig_e3a_sigma_sweep.png"), 800)
''')
code('''
s3b = pd.read_csv(os.path.join(OUT, "e3b_n_sweep_summary.csv"))
print(s3b.pivot_table(index=["sigma", "n"], columns="method", values="mean_nrf").round(3))
show_image(os.path.join(FIG, "fig_e3b_n_sweep.png"), 800)
s3c = pd.read_csv(os.path.join(OUT, "e3c_L_sweep_summary.csv"))
print(s3c.pivot_table(index=["sigma", "L"], columns="method", values="mean_nrf").round(3))
show_image(os.path.join(FIG, "fig_e3c_L_sweep.png"), 800)
''')

md("## 9. Mở rộng: thống kê sai số, độ ổn định, điều kiện áp dụng (A8)\nSo sánh cặp trên cùng hạt giống (Wilcoxon signed-rank, CI bootstrap 95% của sai khác nRF), và độ biến thiên của trung bình giữa 5 lô độc lập.")
code('''
pc = pd.read_csv(os.path.join(OUT, "e4_paired_comparisons.csv"))
print(pc[pc.source == "E3a"][["sigma", "A", "B", "mean_diff", "ci_lo", "ci_hi", "B_better", "ties", "A_better", "wilcoxon_p"]].round(4).to_string(index=False))
print("\\nĐộ ổn định giữa 5 lô (n=16, L=1000):")
print(pd.read_csv(os.path.join(OUT, "e4_stability_summary.csv")).round(3).to_string(index=False))
''')

md("""
## Kết luận ngắn (xem báo cáo để thảo luận đầy đủ)
- Khi đồng hồ phân tử đúng, ba phương pháp cho độ chính xác gần như ngang nhau; UPGMA và WPGMA có thể nhỉnh hơn NJ khi dữ liệu ít (n nhỏ hoặc L ngắn).
- Khi tốc độ tiến hóa giữa các nhánh không đều, UPGMA và WPGMA giảm độ chính xác rõ rệt, còn NJ giảm chậm hơn; UPGMA và WPGMA gần như không khác nhau.
- Kết luận chỉ áp dụng cho các điều kiện mô phỏng đã khảo sát (JC69, cây coalescent, 16 loài, ...). Trên dữ liệu thật cần dữ liệu NCBI do nhóm chạy.
""")
