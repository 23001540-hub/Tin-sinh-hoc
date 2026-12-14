# Change log

## 1.0.0
- Thêm `treetools`: `newick` (đọc/ghi, kiểm tra, patristic, Robinson-Foulds không gốc), `distances` (p, JC69), `cluster` (UPGMA, WPGMA, Neighbor-Joining), `simulate` (coalescent, nhiễu tốc độ nhánh, JC69), `msa` (FASTA, làm sạch, center-star có dải), `ncbi` (E-utilities).
- Thêm 63 test `unittest` (ví dụ tính tay, trường hợp biên, đầu vào sai, tính bất biến, đối chiếu scipy và bản cài đặt tham chiếu thuần Python).
- Thêm `experiments/run_experiments.py` (A5-A8) và `experiments/make_figures.py`.
- Thêm notebook `notebooks/Project_UPGMA_WPGMA_NJ.ipynb`.
- Sửa trong quá trình phát triển (ghi lại để minh bạch):
  - test hòa 4 taxon: kỳ vọng ban đầu sai (mọi khoảng cách bằng 1 cho nhánh nội bộ dài 0), đã sửa kỳ vọng theo tính tay.
  - test phản ví dụ UPGMA: cây 4 lá ((A:1,B:1),(C:5,D:1)) không làm UPGMA sai (n = 4 chỉ có một phân hoạch không tầm thường); thay bằng ((A:5,B:1):1,(C:5,D:1):1).
  - test độ dài âm của NJ: ma trận viết tay không gây độ dài âm; thay bằng ma trận ngẫu nhiên có hạt giống cố định.
