# Thư mục dữ liệu

- `ncbi_16S/16S_raw.fasta` và `ncbi_16S/16S_metadata.tsv`: **do nhóm tạo** khi chạy notebook (mục 2) với `USE_NCBI = True` trên máy có Internet. Siêu dữ liệu gồm accession, truy vấn, ngày truy xuất, độ dài.
- Chưa có dữ liệu NCBI trong gói này: môi trường soạn không có Internet. Khi chưa có tệp, notebook chạy ở chế độ MOCK (dữ liệu mô phỏng có chèn/xóa, chỉ để kiểm tra pipeline và luôn in dòng `NGUỒN DỮ LIỆU: MOCK ...`).
- Dữ liệu mô phỏng (A5-A8) không cần lưu vì sinh lại được bằng hạt giống cố định (`BASE_SEED` trong `experiments/run_experiments.py`).

## Truy vấn NCBI mặc định
`"<loài>"[Organism] AND "16S ribosomal RNA"[Title] AND refseq[filter]`, lấy bản ghi đầu tiên. Danh sách loài nằm trong notebook (`ORGANISMS`). Nếu truy vấn không trả kết quả cho một loài, dòng đó có `status = NOT_FOUND` trong bảng siêu dữ liệu; nhóm có thể thay bằng accession cụ thể sau khi kiểm tra trên trang NCBI.
