# Tái lập Mlinarič et al. (2026): AD so với FTD

Thư mục này tái lập pipeline của Mlinarič, Van Den Kerchove, Barinaga và Van
Hulle, *EEG-based classification of Alzheimer's disease and frontotemporal
dementia using functional connectivity* (Scientific Reports, 2026), chỉ cho
bài toán **AD vs FTD**. Positive class là FTD, đúng mô tả “FTD vs AD” trong phần
Methods của bài.

## Mốc cần đối chiếu

| Mô hình | Mốc ROC-AUC mức subject |
|---|---:|
| Stacking đầy đủ | 0,6510 |
| Base tốt nhất: delta + cross-correlation + Log-Euclidean FgMDM | 0,7065 |

Bài dùng LOSOCV và lấy trung bình xác suất epoch để tạo đúng một xác suất cho
mỗi subject. Đây cũng là đơn vị đánh giá duy nhất của implementation này.

## Dữ liệu và khóa phiên bản

- OpenNeuro `ds004504` v1.0.5, DOI
  `10.18112/openneuro.ds004504.v1.0.5`;
- snapshot Git: `9b09fc8c0d72b0e619653dde75d84f5c863ecf1d`;
- 36 AD + 23 FTD; HC không đi vào task này;
- dùng 88 file derivatives đã ASR + ICA của nhà cung cấp;
- `checksums/ds004504-v1.0.5-derivatives.sha256` khóa từng file.

Đã đối chiếu metadata git-annex: toàn bộ 88 đường dẫn và SHA-256 của derivatives
v1.0.5 giống snapshot v1.0.9 đang có ở `../data/01_raw/ds004504`. Vì vậy dữ liệu
local hiện tại dùng được cho reproduction này mà không tráo nội dung tín hiệu.

## Pipeline

1. Common-average reference, epoch 5 giây không overlap.
2. AutoReject (nội suy/loại epoch), sau đó Butterworth bậc 4 cho delta, theta,
   alpha, beta và gamma.
3. 12 ma trận functional connectivity 19×19: covariance, correlation,
   cross-covariance, cross-correlation, CSD, coherence, mutual information,
   entropy correlation coefficient, amplitude-envelope covariance/correlation,
   PLV và amplitude-weighted PLV.
4. Higham nearest-SPD projection cho mọi ma trận; khi đọc cache float32, chuyển
   sang float64 và áp dụng eigenvalue floor tương đối `1e-6` trước matrix log.
5. FgMDM với AIRM, Log-Euclidean và Euclidean cho bảng base model.
6. Stacking AD/FTD dùng Log-Euclidean, ba dải delta/alpha/gamma và sáu metric
   chuẩn hóa (`correlation`, `cross_correlation`, `coherence`,
   `entropy_correlation`, `amplitude_envelope_correlation`, `wplv`).
7. Trong từng outer LOSO: class-distinctiveness filter top 50%, OOF predictions
   từ 5 fold phân tầng theo subject, greedy forward selection, rồi Logistic
   Regression Elastic Net (`alpha=1`, `l1_ratio=0.15`). Mọi bước học chỉ thấy
   training subjects. Sample weight của mỗi epoch là nghịch đảo số epoch của
   subject.

## Cài và chạy

Từ thư mục `mlinaric2026/`:

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/mlinaric2026 --config config.yaml verify

# Smoke test tách riêng trong cache/smoke-2, không làm bẩn cache chính.
.venv/bin/mlinaric2026 --config config.yaml extract \
  --subject-limit-per-class 2 --bands delta \
  --metrics cross_correlation --disable-autoreject

# Trích đủ 60 feature families cho 59 subject AD/FTD.
.venv/bin/mlinaric2026 --config config.yaml extract
.venv/bin/mlinaric2026 --config config.yaml audit

# Base model quan trọng nhất trước.
.venv/bin/mlinaric2026 --config config.yaml base \
  --bands delta --metrics cross_correlation --distances logeuclid

# Bảng đầy đủ 5 × 12 × 3 và stacked ensemble (rất tốn thời gian).
.venv/bin/mlinaric2026 --config config.yaml base
.venv/bin/mlinaric2026 --config config.yaml stack

PYTHONPATH=src .venv/bin/pytest
```

`run_all_verbose.sh` chạy toàn bộ và lưu log. Full nested stacking gồm hàng nghìn
lượt fit FgMDM, nên nên chạy trên máy nhiều RAM/CPU và giữ cache giữa các lần.

## Đầu ra

- `cache/manifest.csv`: subject, nhãn, số epoch, fingerprint protocol;
- `cache/sub-*.npz`: 60 ma trận connectivity cho từng subject;
- `results/base_metrics.csv` và `base_subject_predictions.csv`;
- `results/stack_metrics.csv`, `stack_subject_predictions.csv`;
- `results/stack_feature_selection.csv`: filter rank, wrapper selection và hệ số
  theo từng outer fold.

## Giới hạn tái lập

Bài không công bố code và thiếu cấu hình AutoReject, Welch CSD/coherence, chuẩn
hóa cross-covariance, solver Logistic Regression, seed/fold, cùng công thức triển
khai chi tiết của class-distinctiveness. `config.yaml` khóa rõ các lựa chọn của
implementation này; chúng là giả định tái lập, không được trình bày như tham số
nguyên bản của tác giả. Vì vậy mục tiêu là tái lập thiết kế và kiểm tra độ gần
với 0,6510/0,7065, không hứa tái tạo bit-for-bit.

Correction ngày 13/05/2026 sửa bốn phương trình hiển thị trong PDF. Code và tài
liệu ở đây theo bản bài báo đã cập nhật.

## Tham chiếu

- Mlinarič T, Van Den Kerchove A, Barinaga ZI, Van Hulle MM. Scientific Reports
  16, 4903 (2026). DOI: `10.1038/s41598-026-35316-9`.
- Correction. Scientific Reports 16, 15054 (2026). DOI:
  `10.1038/s41598-026-49348-8`.

