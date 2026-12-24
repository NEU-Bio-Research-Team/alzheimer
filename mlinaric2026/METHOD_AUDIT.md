# Method audit

| Hạng mục | Bài báo | Implementation | Trạng thái |
|---|---|---|---|
| Dataset | ds004504 v1.0.5 | Tag/DOI/SHA-256 khóa trong YAML + manifest | Khớp |
| Task | FTD vs AD, FTD positive | AD=0, FTD=1 | Khớp |
| Epoch | 5 s, không overlap | 5 s, không overlap | Khớp |
| Reference | common average | common average | Khớp |
| Bands | 5 bands, Butterworth order 4 | SOS Butterworth order 4, zero-phase | Có giả định zero-phase |
| AutoReject | có dùng | tham số ghi rõ trong YAML | Tác giả thiếu tham số |
| FC | 12 metrics × 5 bands | đủ 60 matrix families | Khớp về họ metric |
| CSD/coherence | thiếu Welch settings | Hann 1 s, overlap 50% | Giả định |
| XCov | max absolute lag | biased normalization, full lag | Giả định normalization |
| MI/ECC | Freedman–Diaconis per subject | bins per subject và band | Diễn giải hợp lý |
| SPD repair | Higham | Higham at extraction + float64 relative eigenvalue floor (`1e-6`) at evaluation | Khớp, thêm stability floor |
| Base | FgMDM, 3 distances | pyRiemann FgMDM, 3 distances | Khớp |
| Outer evaluation | LOSOCV subject | LOSOCV subject | Khớp |
| Aggregation | mean epoch probability | mean epoch probability | Khớp |
| Weights | inverse epochs/subject | inverse epochs/subject | Khớp |
| Filter | class-distinctiveness top 50% | between/within geodesic score top 50% | Công thức chi tiết chưa công bố |
| Wrapper | greedy SFS, internal 5-fold AUC | grouped stratified 5-fold AUC | Khớp thiết kế |
| Meta model | Elastic Net alpha=1, ratio=.15 | sklearn SAGA, C=1/alpha | Solver là giả định |

Không dùng MMSE, tuổi hoặc giới tính làm feature. Không có epoch của cùng subject
ở cả train và validation/test trong bất kỳ fold nào.

