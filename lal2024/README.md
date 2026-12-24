# Tái lập Lal et al. (2024): AD so với FTD

Thư mục này tái lập kiến trúc thực nghiệm của Lal, Chikkankod và Longo (2024)
cho riêng bài toán nhị phân **Alzheimer's disease (AD) vs frontotemporal dementia
(FTD)**. Pipeline dùng dữ liệu đã làm sạch do tác giả dataset cung cấp, 19 kênh,
500 Hz, cửa sổ 1 giây, overlap 50% và 90%, năm nhóm đặc trưng và bốn bộ phân
loại.

## Khóa dữ liệu

- Accession: `ds004504`
- Snapshot: `1.0.9`
- DOI: `10.18112/openneuro.ds004504.v1.0.9`
- OpenNeuro git snapshot: `63b2ec152bc3cd4487d131124f10f767ebe543bc`
- Nguồn tín hiệu: `derivatives/sub-*/eeg/*_task-eyesclosed_eeg.set`
- Manifest: `checksums/ds004504-v1.0.9-derivatives.sha256`
- SHA-256 của chính manifest: `4ef69150b9cc533e80fe9b18cb7666a582e0f90cdfc82a120f11e5a4d533d960`
- Thuật toán checksum: SHA-256; manifest chứa checksum chính thức từ khóa
  `SHA256E` của git-annex cho đủ 88 file derivatives.

Snapshot có 36 AD, 23 FTD và 29 HC; pipeline này chỉ chọn 59 subject AD/FTD.
Không dùng MMSE hay metadata lâm sàng làm feature.

## Thiết kế đánh giá

Mỗi seed tạo split 80:20 bằng stratification trên **subject**, không phải window.
Trên 80% train, số fold là `min(15, số subject của lớp ít hơn)`. Mỗi fold ánh xạ
subject thành toàn bộ window tương ứng, vì vậy một subject không bao giờ xuất hiện
ở cả hai phía của một split.

Trong từng fold, pipeline là:

1. `StandardScaler` chỉ cho KNN;
2. `SMOTE.fit_resample` chỉ trên training windows của fold;
3. classifier;
4. đánh giá trên validation windows nguyên bản.

Sau CV, model được fit lại trên toàn bộ train (SMOTE vẫn chỉ thấy train), rồi test
trên 20% subject chưa từng thấy và **không SMOTE**. Xác suất subject là trung bình
xác suất FTD của các window. Kết quả lưu cả mức window (để so sánh bài báo) và mức
subject (kết luận chính, tránh một subject dài chi phối metric).

Positive class là FTD. Do đó `Recall/Sensitivity` là sensitivity đối với FTD.
Precision, Recall, F1 dùng threshold 0.5; ROC-AUC dùng xác suất FTD.

## Đặc trưng

Mỗi họ đặc trưng được đánh giá riêng như bài báo:

- SVD entropy: embedding order 3, delay 1, log cơ số 2, không normalize;
- Higuchi fractal dimension: `kmax=10`;
- ZCR: tỷ lệ đổi dấu giữa hai sample liên tiếp;
- DFA: detrend tuyến tính, 10 scale log-spaced từ 4 đến 10% độ dài window;
- Hjorth: mobility và complexity cho từng kênh (38 cột).

Các tham số mà bài báo không công bố đầy đủ đã được ghi tường minh trong
`config.yaml`; thay đổi chúng tạo một protocol khác. Hình phương pháp ghi FIR
1--40 Hz trong khi phần văn bản mô tả derivatives 0.5--45 Hz. Mặc định áp dụng
thêm FIR 1--40 Hz theo hình; đặt `analysis_bandpass_hz: null` để dùng derivatives
nguyên trạng.

KNN được khóa đúng yêu cầu: `k=6`, Euclidean, `p=2`, uniform weights,
`leaf_size=30`. RF, Extra Trees và XGBoost có tham số tường minh trong YAML vì
bài báo không cung cấp đủ hyperparameter để tái lập bit-for-bit.

## Chạy

Từ thư mục này:

```bash
python -m venv .venv
.venv/bin/pip install -e .

# participants.tsv đã có ở root dataset; tải đúng 88 derivatives và kiểm checksum
.venv/bin/lal2024 --config config.yaml download
.venv/bin/lal2024 --config config.yaml verify

# Trích feature cache cho cả overlap
.venv/bin/lal2024 --config config.yaml extract

# 5 feature × 2 overlap × 4 classifier × 5 seed; có thể chạy lâu
.venv/bin/lal2024 --config config.yaml run

# Topomap importance theo kênh cho tree model tốt nhất
.venv/bin/lal2024 --config config.yaml plot

# Kiểm thử nhanh code/invariant chống leakage
.venv/bin/pip install pytest==8.3.2
.venv/bin/pytest
```

Smoke test đọc hai subject mỗi lớp:

```bash
.venv/bin/lal2024 --config config.yaml extract --subject-limit-per-class 2
```

Không dùng cache smoke test để chạy báo cáo chính; hãy xóa `cache/` rồi trích đủ
59 subject.

## Đầu ra

`results/` gồm:

- `subject_splits.csv`: split theo seed để audit;
- `cv_fold_metrics.csv`: metric từng fold;
- `per_seed_metrics.csv`: CV mean và held-out test cho từng seed;
- `subject_predictions.csv`: xác suất/prediction từng subject test;
- `feature_importance.csv`: importance theo kênh cho các tree model;
- `summary_mean_sd.csv`: cột số và chuỗi `mean ± sample SD` qua 5 seed;
- `topomaps/*.png`: bản đồ da đầu theo feature/overlap.

## Phạm vi tái lập

Bài báo báo cáo cả AD/HC và FTD/HC; yêu cầu hiện tại chỉ là AD/FTD. Việc thêm
subject-level aggregation và SMOTE fold-local là bản tái lập chống leakage chặt
hơn, nên không nên kỳ vọng metric khớp đúng bảng window-level của bài báo.
Pipeline này phục vụ nghiên cứu, không phải công cụ chẩn đoán lâm sàng.

## Tài liệu tham chiếu

- Lal S, Chikkankod R, Longo L. *A Comparative Study on Feature Extraction
  Techniques for the Discrimination of Frontotemporal Dementia and Alzheimer's
  Disease with Electroencephalography in Resting-State Adults*. Brain Sciences.
  2024;14(4):335. DOI: `10.3390/brainsci14040335`.
- Miltiadous A, et al. *A Dataset of Scalp EEG Recordings of Alzheimer's Disease,
  Frontotemporal Dementia and Healthy Subjects from Routine EEG*. Data.
  2023;8(6):95. DOI: `10.3390/data8060095`.

