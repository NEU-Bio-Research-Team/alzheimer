#!/usr/bin/env python3
"""Verify common-split predictions and report subject-level benchmark estimates."""

from collections import Counter
import csv

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss, recall_score, roc_auc_score)

from scripts.run_p2_5 import (CONFIG, OUT, REPORT, ROOT, SETTINGS, digest, guard, read_json, split_manifest, write_json)
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot

METHODS = ("B0", "FE nested", "Cai", "Lal", "Mlinarič")


def scores_for_method(rows, folds, labels, name):
    by_repeat = {}
    for row, split in zip(rows, folds, strict=True):
        assert (row["repeat"], row["fold"], row["test_subjects"]) == (split["repeat"], split["fold"], split["test"])
        assert row["y_true"] == [labels[key] for key in split["test"]]
        assert row["threshold"] == 0.5
        probabilities = np.asarray(row["p_ftd"])
        assert probabilities.shape == (len(split["test"]),)
        assert np.isfinite(probabilities).all() and np.all((0 <= probabilities) & (probabilities <= 1))
        assert row["y_pred"] == (probabilities >= row["threshold"]).astype(int).tolist()
        existing = by_repeat.setdefault(split["repeat"], {})
        assert set(existing).isdisjoint(split["test"])
        existing.update(zip(split["test"], probabilities, strict=True))
        if name == "FE nested":
            choices = [(loss, float(c), j) for j, candidate in enumerate(SETTINGS["fe_candidates"])
                       for c, loss in row["inner_mean_log_loss"]["/".join(candidate)].items()]
            _, c, j = min(choices)
            assert (row["branch"], row["C"]) == ("/".join(SETTINGS["fe_candidates"][j]), c)
        if name == "Lal":
            assert row["candidate"] == SETTINGS["lal"][int(np.argmax(np.mean(row["inner_auc"], axis=1)))]
        if name == "Mlinarič":
            inner = [key for part in row["inner_test"] for key in part]
            assert len(row["inner_test"]) == 5
            assert len(inner) == len(set(inner)) and set(inner) == set(split["train"])
            assert all({labels[k] for k in keys} == {0, 1} for keys in row["inner_test"])
    for score in by_repeat.values():
        assert set(score) == set(labels)
    return np.array([[by_repeat[i][key] for key in sorted(labels)] for i in range(5)])


def metrics(y, scores):
    pred = scores >= .5
    recall = recall_score(y, pred, labels=[0, 1], average=None)
    return {"auc": roc_auc_score(y, scores), "ba": balanced_accuracy_score(y, pred),
            "log_loss": log_loss(y, scores, labels=[0, 1]), "macro_f1": f1_score(y, pred, average="macro"),
            "ftd_sensitivity": recall[1], "ad_specificity": recall[0]}


def bootstrap_auc(y, scores, weights):
    """Calculate weighted AUC using the pairwise definition including ties."""
    wa, wb = weights[:, y == 1], weights[:, y == 0]
    denominator = wa.sum(axis=1) * wb.sum(axis=1)
    results = []
    for p in scores:
        a, b = p[y == 1, None], p[None, y == 0]
        wins = (a > b).astype(float) + .5 * (a == b)
        results.append(np.sum((wa @ wins) * wb, axis=1) / denominator)
    return np.mean(results, axis=0)


def main():
    folds, labels, baselines = split_manifest()
    saved = read_json(OUT / "splits.json")
    assert saved == {"labels": labels, "folds": folds}
    files = {"B0": "b0.json", "FE nested": "fe_nested.json", "Cai": "cai.json"}
    all_rows = {name: read_json(OUT / path) for name, path in files.items()}
    def lal_row(i):
        locations = [OUT / directory / f"{i:02}.json" for directory in ("lal", "lal_shard")]
        rows = [read_json(p) for p in locations if p.exists()]
        if not rows:
            raise FileNotFoundError(f"Lal fold {i} is pending")
        assert all(row == rows[0] for row in rows)
        return rows[0]

    all_rows["Lal"] = [lal_row(i) for i in range(len(folds))]
    all_rows["Mlinarič"] = [read_json(OUT / "mlinaric" / f"{i:02}.json") for i in range(len(folds))]
    for row, old in zip(all_rows["B0"], baselines, strict=True):
        np.testing.assert_array_equal(row["p_ftd"], np.asarray(old["class_probabilities"])[:, 1])
    y = np.array([labels[key] for key in sorted(labels)])
    scores = {name: scores_for_method(all_rows[name], folds, labels, name) for name in METHODS}
    rng = np.random.default_rng(SETTINGS["seed"])
    weights = rng.exponential(size=(SETTINGS["bootstrap_draws"], len(y)))
    base = bootstrap_auc(y, scores["B0"], weights)
    source_versions = {"B0": "raw ds004504 1.0.9", "FE nested": "raw ds004504 1.0.9", "Cai": "derivative 1.0.9",
                       "Lal": "derivative 1.0.9", "Mlinarič": "derivative 1.0.5"}
    text = ["# Benchmark P2.5 · AD/FTD", "",
            "So sánh 59 người AD/FTD (36 AD, 23 FTD) trên cùng 25 outer fold. B0 là đối chứng chính. "
            "AUC chính gộp đủ 59 dự đoán FTD ngoài mẫu trong từng repeat rồi lấy trung bình. "
            "Các metric ngưỡng dùng 0,5. CI AUC dùng bootstrap ghép cặp 2.000 draw theo người và có điều kiện "
            "trên dự đoán đã fit.", "",
            "| Phương pháp | Nguồn | AUC | Δ AUC so với B0 | CI 95% | BA | Log-loss | Macro-F1 | Độ nhạy FTD | Độ đặc hiệu AD |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    results = {}
    exploratory_rows = []
    variants = {"Cai": "Cai · audited train-only", "Lal": "Lal · chọn giữa hai cấu hình"}
    for name in METHODS:
        repeats = [metrics(y, p) for p in scores[name]]
        means = {k: float(np.mean([row[k] for row in repeats])) for k in repeats[0]}
        delta = means["auc"] - float(np.mean([roc_auc_score(y, p) for p in scores["B0"]]))
        ci = np.quantile(bootstrap_auc(y, scores[name], weights) - base, [.025, .975]).tolist()
        results[name] = {"repeat_metrics": repeats, "mean": means, "delta_auc_vs_b0": delta,
                         "delta_auc_interval_95": ci, "source": source_versions[name],
                         "status": "adapted_exploratory" if name in variants else "primary"}
        (exploratory_rows if name in variants else text).append(f"| {variants.get(name, name)} | {source_versions[name]} | {means['auc']:.4f} | {delta:+.4f} | "
                    f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {means['ba']:.4f} | {means['log_loss']:.4f} | "
                    f"{means['macro_f1']:.4f} | {means['ftd_sensitivity']:.4f} | {means['ad_specificity']:.4f} |")
    text.extend(["", "## Lượt khám phá có điều chỉnh phương pháp", "",
                 "Cai dùng tiền lọc trong tập train thay cho tiền lọc toàn mẫu được mô tả trong bài. "
                 "Lal dùng thêm quy tắc chọn giữa hai cấu hình theo inner fold của dự án. "
                 "Hai hàng dưới đây mô tả các biến thể đã chạy. Xem [quyết định về phương pháp](quyet_dinh_phuong_phap.md).",
                 "", text[4], text[5], *exploratory_rows])
    check = read_json(OUT / "mlinaric_backend_check.json")
    source = read_json(OUT / "sources.json")
    for item in source["sources"].values():
        for path, expected in item.get("cache", {}).items():
            assert digest(ROOT / path) == expected
    counts = Counter((row["branch"], row["C"]) for row in all_rows["FE nested"])
    lal = Counter(f"{row['candidate']['feature']}/{row['candidate']['classifier']}" for row in all_rows["Lal"])
    text.extend(["", "## Dữ liệu và lựa chọn", "",
                 f"- SHA-256 của 59 file derivative được đọc thực tế khớp giữa các nguồn "
                 f"v1.0.5 và v1.0.9, với {source['derivative_files_matched']}/59 file khớp, 0 khác và 0 thiếu. "
                 "Cai, Lal và Mlinarič dùng derivative, còn B0 và FE dùng EEG thô. "
                 "Bảng so sánh các pipeline hoàn chỉnh nên khác biệt có thể gồm cả tiền xử lý.",
                 f"- FE nested chọn nhánh và C hoàn toàn theo inner log-loss. Lượt refit outer trùng "
                 f"dự đoán FE-P2 tương ứng với sai khác xác suất tối đa "
                 f"{max(row['refit_max_diff'] for row in all_rows['FE nested']):.3g}.",
                 *[f"  - {branch}, C = {c:g}, {n}/25 fold." for (branch, c), n in sorted(counts.items())],
                 "- BA 0,617 của L4 average reference + chiếu với Butterworth là số hồi cứu FE-P2.",
                 "- Cai dùng Graph–LASSO–Gaussian NB theo nhánh audited, với scaler, SMOTE, lọc ứng viên "
                 "và LASSO fit trong outer-train.",
                 "- Lal chọn trong inner CV giữa hai cấu hình được cố định theo báo cáo lịch sử trên cùng cohort. "
                 f"Số outer fold chọn từng cấu hình là {dict(lal)}. Benchmark dùng inner fold dự án để chọn cấu hình. SMOTE chỉ chạy trên tập fit.",
                 "- Mlinarič giữ stack gốc và inner 5-fold theo người. Chỉ thay outer split. Cách tính "
                 f"Log-Euclidean tương đương bằng cache được kiểm tra với mã tham chiếu, sai khác xác suất "
                 f"base lớn nhất {max(check.values()):.3g} trên 18 họ đặc trưng của outer fold đối chiếu.",
                 "- AUC LOSO lịch sử của Mlinarič là 0,318 theo giao thức tái lập gốc. "
                 "Kết quả trên split chung ở bảng là benchmark P2.5. FE-P1 cân bằng và phân tầng thuộc phân tích cơ chế.", "",
                 f"Đã kiểm tra {len(METHODS)*len(folds)} dòng model–fold và {len(METHODS)*5*len(y)} dự đoán cấp người."])
    with (ROOT / "cai2026/results/audited_summary_metrics.csv").open(newline="") as stream:
        cai_historical = next(float(row["roc_auc"]) for row in csv.DictReader(stream)
                              if (row["feature_group"], row["strategy"], row["classifier"]) ==
                              ("graph", "lasso", "gnb"))
    with (ROOT / "lal2024/results/summary_mean_sd.csv").open(newline="") as stream:
        lal_historical = {(row["feature"], row["classifier"]): float(row["roc_auc_mean"])
                          for row in csv.DictReader(stream)
                          if row["overlap"] == "0.5" and row["stage"] == "test" and row["level"] == "subject"}
    text.extend(["", "## Kết quả tái lập lịch sử theo giao thức riêng", "",
                 "| Phương pháp | Giao thức lịch sử | AUC đã lưu |", "|---|---|---:|",
                 f"| Cai Graph–LASSO–GNB | Audited LOSO | {cai_historical:.4f} |",
                 *[f"| Lal {spec['feature']}/{spec['classifier']} | Holdout 80:20 theo người, trung bình 5 seed | "
                   f"{lal_historical[spec['feature'], spec['classifier']]:.4f} |" for spec in SETTINGS["lal"]],
                 "| Mlinarič stack gốc | LOSO | 0.3176 |"])
    write_json(OUT / "metrics.json", results)
    (REPORT / "tong_hop.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    preregistration = read_json(OUT / "registration.json")
    assert_snapshot(preregistration["sha256"])
    files = [CONFIG, ROOT / "tests/test_p2_5.py", *ROOT.glob("scripts/*p2_5.py"), *REPORT.glob("*.md"),
             *[p for p in OUT.rglob("*.json") if p.name != "manifest.json"]]
    for data in source["sources"].values():
        files.extend(ROOT / path for path in data.get("cache", {}))
    for directory, module in (("cai2026", "cai2026"), ("lal2024", "lal2024"), ("mlinaric2026", "mlinaric2026")):
        files.extend((ROOT / directory / "src" / module).glob("*.py"))
    hashes = snapshot(files)
    write_json(OUT / "manifest.json", {**preregistration, "sha256": hashes,
                                     "verified_model_fold_rows": len(METHODS)*len(folds),
                                     "verified_predictions": len(METHODS)*5*len(y)})
    assert_snapshot(hashes)
    print(f"Verified {len(METHODS)*len(folds)} model-folds and {len(METHODS)*5*len(y)} subject predictions.")


if __name__ == "__main__":
    with guard():
        main()
