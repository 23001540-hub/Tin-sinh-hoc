# So sánh UPGMA, WPGMA và Neighbor-Joining (MAT3390, project)

Mã nguồn cho đề tài: tái dựng cây phát sinh loài từ ma trận khoảng cách bằng ba thuật toán tự cài đặt (UPGMA, WPGMA, Neighbor-Joining), kèm tính khoảng cách p và Jukes-Cantor, mô phỏng tiến hóa có cây thật biết trước, và đánh giá bằng khoảng cách Robinson-Foulds (topology không gốc), thời gian và bộ nhớ.

## Cấu trúc
```
treetools/        thư viện: newick.py, distances.py, cluster.py, simulate.py, msa.py, ncbi.py, errors.py
tests/            63 test unittest (+ reference.py: bản cài đặt tham chiếu độc lập)
experiments/      run_experiments.py (A5-A8), make_figures.py, lib_exp.py
notebooks/        Project_UPGMA_WPGMA_NJ.ipynb (chạy toàn bộ pipeline)
data/             hướng dẫn dữ liệu NCBI
results/          CSV, summary.json, figures/ (kết quả dùng trong báo cáo)
requirements.txt  CHANGELOG.md
```

## Cài đặt
```
python -m venv .venv && source .venv/bin/activate     # tùy chọn
pip install -r requirements.txt
```
Python ≥ 3.9. Chỉ ô đối chiếu Biopython trong notebook cần `biopython`.

## Chạy
| Việc | Lệnh | Thời gian (1 CPU) |
|---|---|---|
| Chạy test | `python -m unittest discover -s tests -t .` | vài giây |
| Chạy thực nghiệm A5-A8 | `python experiments/run_experiments.py` | khoảng 1 phút |
| Chạy nhanh để thử | `python experiments/run_experiments.py --quick --out /tmp/res` | vài giây |
| Vẽ hình | `python experiments/make_figures.py` | vài giây |
| Notebook | mở `notebooks/Project_UPGMA_WPGMA_NJ.ipynb`, Restart and Run all | khoảng 1-2 phút |

Mọi kết quả mô phỏng tái lập được: hạt giống cố định `BASE_SEED = 20261221`.

## Dùng thư viện
```python
from treetools import upgma, wpgma, neighbor_joining, distance_matrix, to_newick, rf_distance
names, D, info = distance_matrix(alignment_dict, method="jc", on_saturated="cap")
tree = neighbor_joining(D, names)
print(to_newick(tree))
```

## Chính sách (quyết định thiết kế)
- **Ký tự:** chỉ A, C, G, T, gap `-` và mã IUPAC viết hoa; ký tự khác hoặc chữ thường gây lỗi `INVALID_SYMBOL` (không tự sửa). Gap và ký tự nhập nhằng bị xóa theo cặp khi tính khoảng cách.
- **Bão hòa JC69:** p ≥ 0,75 gây `SATURATED`; `on_saturated="cap"` đặt d = 5 và đếm số cặp bị chặn.
- **Hòa trong thuật toán:** chọn cặp đầu tiên theo thứ tự (i, j) của ma trận; kết quả xác định.
- **NJ:** cây không gốc, gốc ba nhánh; độ dài âm được giữ nguyên (đếm bằng `count_negative_lengths`), chỉ đưa về 0 khi `clamp_negative=True`.
- **Đầu vào ma trận:** vuông, đối xứng, đường chéo 0, không âm, hữu hạn, tên không trùng; vi phạm gây lỗi có mã (`NOT_SQUARE`, `NOT_SYMMETRIC`, ...). Dữ liệu không bị sửa.

## Giới hạn đã biết
- Môi trường soạn không có Internet và không có Biopython: **chưa** truy xuất 16S rRNA thật từ NCBI và **chưa** chạy đối chiếu Biopython. Hai việc này cần chạy trên Colab/máy có Internet (xem `data/README.md` và notebook mục 2, 5).
- Mô phỏng dùng JC69, cây coalescent và nhiễu tốc độ nhánh lognormal; không có chèn/xóa hay tốc độ khác nhau giữa các vị trí.
- Gióng hàng nhiều chuỗi là center-star với Needleman-Wunsch có dải: đủ cho 8-12 chuỗi 16S, không thay thế MAFFT/MUSCLE.
