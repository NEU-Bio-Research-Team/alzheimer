# Method audit

| Hạng mục | Cài đặt trong thư mục này | Ghi chú |
|---|---|---|
| Task | AD (0) vs FTD (1) | HC bị loại trước split |
| Dataset | ds004504 v1.0.9 derivatives | 88 SHA-256 trong manifest |
| Tín hiệu | 19 kênh, 500 Hz | thứ tự kênh canonical bị khóa |
| Window | 500 sample | không padding phần dư |
| Overlap | 50%, 90% | step 250 và 50 sample |
| Features | SVD entropy, HFD, ZCR, DFA, Hjorth | đánh giá từng họ riêng |
| Models | KNN, RF, XGBoost, Extra Trees | KNN đúng cấu hình yêu cầu |
| Outer split | 80:20 stratified subject | 5 seed độc lập |
| Inner CV | tối đa 15-fold stratified subject | tự giảm nếu lớp ít không đủ |
| SMOTE | fit trong training fold | không bao giờ fit validation/test |
| Primary metric level | subject | mean window probability |
| Secondary metric level | window | hỗ trợ đối chiếu bài gốc |
| Metrics | Accuracy, Precision, Sensitivity, F1, ROC-AUC | FTD là positive class |
| Repeats | seeds 11, 22, 33, 44, 55 | lưu từng seed; mean và sample SD |

## Kiểm soát leakage

- Split được tạo từ bảng một dòng mỗi subject rồi mới ánh xạ về window.
- Overlap windows của cùng subject luôn nằm trong cùng partition.
- Scaling của KNN nằm trong imbalanced-learn pipeline.
- SMOTE nằm sau scaler và trước classifier trong pipeline, vì vậy mỗi lần `fit`
  chỉ nhận training subset của fold.
- Test được dự đoán trực tiếp; không gọi `fit_resample` trên test.
- `subject_splits.csv`, `cv_fold_metrics.csv` và unit tests giữ lại dấu vết audit.

## Sai khác có chủ ý so với bài báo

Bài báo không công bố đầy đủ seed, tham số SVD/HFD/DFA, và hyperparameter của ba
tree ensembles. Bài cũng trình bày metric theo hàng chục nghìn window, dù split
được mô tả là subject-disjoint. Thư mục này ghi rõ mọi tham số còn thiếu và báo
cáo subject-level làm kết quả chính. Đây là tái lập phương pháp có kiểm soát,
không phải tuyên bố tái tạo chính xác các con số đã công bố.

