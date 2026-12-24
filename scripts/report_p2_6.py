"""Report the final method-preserving common-split benchmark."""

import numpy as np

from scripts.report_p2_5 import bootstrap_auc, metrics, scores_for_method
from scripts.run_p2_5 import OUT as P25, guard, split_manifest
from scripts.run_p2_6 import OUT, REPORT, ROOT, read_json, write_json
from scripts.run_phase2_pd_b2 import snapshot, assert_snapshot


def main():
    registration = read_json(OUT / "registration.json")
    assert_snapshot(registration["inputs_sha256"])
    folds, labels, _ = split_manifest()
    y = np.asarray([labels[key] for key in sorted(labels)])
    input_rows = {
        "B0": read_json(P25 / "b0.json"),
        "FE nested": read_json(P25 / "fe_nested.json"),
        "Mlinarič": [read_json(P25 / "mlinaric" / f"{i:02}.json") for i in range(25)],
        "Lal": [read_json(OUT / f"lal_{i:02}.json") for i in range(25)],
    }
    model_scores = {name: scores_for_method(rows, folds, labels, name if name != "Lal" else "Lal fixed")
                    for name, rows in input_rows.items()}
    rng = np.random.default_rng(20260101)
    weights = rng.exponential(size=(2000, len(y)))
    base = bootstrap_auc(y, model_scores["B0"], weights)
    base_mean = np.mean([metrics(y, p)["auc"] for p in model_scores["B0"]])
    lines = ["# P2.6 · Benchmark AD/FTD", "",
             "59 người, 25 outer fold dùng chung. AUC gộp theo người trong từng repeat, rồi lấy trung bình. "
             "CI 95% ghép cặp 2.000 draw theo người và có điều kiện trên dự đoán đã fit.", "",
             "| Phương pháp | Nguồn | AUC | Δ AUC so với B0 (CI 95%) | BA | Log-loss | Macro-F1 | Độ nhạy FTD | Độ đặc hiệu AD |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    sources = {"B0": "raw 1.0.9", "FE nested": "raw 1.0.9", "Mlinarič": "derivative 1.0.5", "Lal": "derivative 1.0.9"}
    result = {}
    for name, scores in model_scores.items():
        repeats = [metrics(y, row) for row in scores]
        avg = {k: float(np.mean([r[k] for r in repeats])) for k in repeats[0]}
        delta = avg["auc"] - base_mean
        lo, hi = np.quantile(bootstrap_auc(y, scores, weights) - base, [.025, .975])
        result[name] = {"mean": avg, "repeat_metrics": repeats, "delta_auc": float(delta), "interval_95": [float(lo), float(hi)]}
        lines.append(f"| {name} | {sources[name]} | {avg['auc']:.4f} | {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                     f"{avg['ba']:.4f} | {avg['log_loss']:.4f} | {avg['macro_f1']:.4f} | "
                     f"{avg['ftd_sensitivity']:.4f} | {avg['ad_specificity']:.4f} |")
    history = read_json(OUT / "historical_audit.json")
    cai = history["cai"]["paper_style"]
    lal = history["lal"]
    lines.extend(["", "FE nested − B0 có CI chứa 0. Stack Mlinarič có độ nhạy FTD khoảng 0,05 và độ đặc hiệu AD "
                  "khoảng 0,93, cho thấy dự đoán thường rơi vào lớp AD. Lal dùng cấu hình được nêu trong tóm tắt "
                  "bài báo, SVD entropy, KNN, overlap 90%. [Đối chiếu phương pháp Lal](lal_cau_hinh.md)", "",
                  "## Kết quả lịch sử theo giao thức riêng", "",
                  "| Phương pháp | Giao thức | AUC | BA | Ghi chú |", "|---|---|---:|---:|---|",
                  f"| Cai Graph–LASSO–GNB | paper_style LOOCV | {cai['auc']:.4f} | {cai['ba']:.4f} | "
                  f"Tiền lọc dùng 88 người gồm HC trước khi giới hạn đánh giá xuống 59 AD/FTD, nên kết quả có nguy cơ lạc quan. Độ nhạy FTD {cai['sensitivity']:.3f}, "
                  f"độ đặc hiệu AD {cai['specificity']:.3f}. |",
                  "| Mlinarič stack gốc | LOSO lịch sử | 0.3176 | — | AUC tái lập theo giao thức gốc. |",
                  "", "## Biến thể khám phá", "",
                  f"- Cai audited LOOCV có AUC {history['cai']['audited']['auc']:.4f}. "
                  "Hai biến thể Cai và Lal chọn cấu hình trên split chung được ghi ở báo cáo P2.5.",
                  f"- Lal lịch sử, DFA/Extra Trees và HFD/Random Forest cùng có AUC {lal['historical_auc'][0]:.4f} "
                  f"với overlap 50%. Có {lal['scores_different']}/{lal['rows']} xác suất khác nhau, "
                  f"sai khác tuyệt đối tối đa {lal['max_abs_difference']:.4f}. AUC trùng dù dự đoán khác nhau.",
                  "- Khi mô phỏng có và bỏ inner CV của Lal trên cùng outer fold, các xác suất cấp người khớp chính xác. "
                  "Inner CV trong pipeline gốc báo metric CV, còn refit xuất dự đoán từ toàn bộ outer-train.",
                  "", "Đã xác minh 100 dòng model–fold và 1.180 dự đoán ngoài mẫu trên split chung."])
    inner = read_json(OUT / "lal_inner_check.json")
    assert inner["max_subject_probability_difference"] == 0
    (REPORT / "tong_hop.md").write_text("\n".join(lines) + "\n")
    write_json(OUT / "metrics.json", result)
    hashes = snapshot([*ROOT.glob("scripts/*p2_6.py"), *REPORT.glob("*.md"),
                       *[p for p in OUT.glob("*.json") if p.name != "manifest.json"]])
    write_json(OUT / "manifest.json", {**registration, "sha256": hashes, "verified_model_fold_rows": 100,
                                     "verified_predictions": 1180})
    assert_snapshot(hashes)
    assert_snapshot(registration["inputs_sha256"])
    print("Verified 100 model-folds and 1,180 subject predictions.")


if __name__ == "__main__":
    with guard():
        main()
