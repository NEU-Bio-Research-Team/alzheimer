#!/usr/bin/env python3
"""Verify FE-P2 fold predictions and report paired comparisons."""

from collections import Counter

import numpy as np

from reports.fe_p0.verify_and_report import verify_rows, repeated_mean, interval
from scripts.run_fe_p2 import ROOT, REPORT, OUT, CONFIG, SETTINGS, frozen, read_json, write_json
from scripts.run_phase2_pd_b2 import snapshot, assert_snapshot


def paired_ba(models, signs, subjects):
    """Reuse one weight draw per subject across folds, repeats and models."""
    subject_index = {key: i for i, key in enumerate(sorted(subjects))}
    rng = np.random.default_rng(SETTINGS["seed"])
    weights = rng.exponential(size=(SETTINGS["bootstrap_draws"], len(subjects)))
    distribution = np.zeros(len(weights))
    point = []
    for rows in zip(*models, strict=True):
        base = rows[0]
        for row in rows[1:]:
            for field in ("repeat", "fold", "test_subjects", "y_true"):
                assert row[field] == base[field]
        y = np.asarray(base["y_true"])
        signed = sum(sign * (np.asarray(row["y_pred"]) == y) for row, sign in zip(rows, signs, strict=True))
        w = weights[:, [subject_index[k] for k in base["test_subjects"]]]
        groups = [y == c for c in np.unique(y)]
        distribution += sum((w[:, mask] @ signed[mask]) / w[:, mask].sum(axis=1) for mask in groups) / len(groups)
        point.append(np.mean([signed[mask].mean() for mask in groups]))
    distribution /= len(point)
    return {"delta_ba": float(np.mean(point)), "interval_95": np.quantile(distribution, [.025, .975]).tolist(),
            "interval_975": np.quantile(distribution, [.0125, .9875]).tolist()}


def verify(task, rows, folds, criterion):
    normalized = []
    for row in rows:
        assert row["criterion"] == criterion
        grid = SETTINGS["classification_grid"]
        path = row["inner_mean_ba" if criterion == "ba" else "inner_mean_log_loss"]
        scores = [path[str(c)] for c in grid]
        index = int(np.argmax(scores) if criterion == "ba" else np.argmin(scores))
        assert row["C"] == grid[index]
        # The existing independent verifier also checks the C field against a
        # BA path. The actual criterion was checked above.
        normalized.append({**row, "inner_mean_ba": {str(row["C"]): 0.0}})
    return verify_rows(task, normalized, folds)


def mean(rows, name):
    return repeated_mean(rows, lambda row: row["metrics"][name])


def main():
    models = read_json(OUT / "fold_predictions.json")
    manifest = read_json(OUT / "fold_manifest.json")
    handling = read_json(OUT / "preprocessing.json")
    spectra = read_json(OUT / "spectra.json")
    frozen_ad = read_json(ROOT / "results/ds004504_b0_b2_dispersion.json")
    folds = {"PD/HC": read_json(ROOT / "manifests/pd_ds004584_splits.json")["folds"],
             **{key: frozen_ad[key]["fold_manifest"] for key in ("AD/FTD/HC", "AD/FTD")}}
    expected_counts = {"PD/HC": 9, "AD/FTD/HC": 21, "AD/FTD": 21}
    actual_counts = Counter(key.split("|")[0] for key in models)
    assert actual_counts == expected_counts, actual_counts

    comparisons = {"selection": {}, "harmonization": {}}
    risks = []
    count = 0
    lines = ["# Kết quả FE-P2", "",
             "Các khoảng ghép cặp có điều kiện trên dự đoán đã fit. Fold lặp có tập train chồng lấn. "
             "Đây là phân tích độ nhạy trên những cohort đã xem.", "",
             "## Mô hình và lựa chọn C", "",
             "| Task | Pipeline | Nhánh | Inner | BA | AUC | Log-loss | Chiều | IQR log₁₀ C | Biên dưới / trên | Số fold theo C |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    for key, outcomes in sorted(models.items()):
        task, mode, name = key.split("|")
        assert manifest[task]["folds"] == folds[task]
        for criterion, rows in outcomes.items():
            count += verify(task, rows, folds[task], criterion)
            counts = Counter(r["C"] for r in rows)
            grid = SETTINGS["classification_grid"]
            spread = float(np.subtract(*np.quantile(np.log10([r["C"] for r in rows]), [.75, .25])))
            risk = f"{counts[grid[0]]}/{len(rows)} · {counts[grid[-1]]}/{len(rows)}"
            frequencies = ", ".join(f"{c:g}×{n}" for c, n in sorted(counts.items()))
            lines.append(f"| {task} | {mode} | {name} | {criterion} | {mean(rows, 'ba'):.4f} | "
                         f"{mean(rows, 'auc'):.4f} | {mean(rows, 'log_loss'):.4f} | "
                         f"{rows[0]['n_features']} | {spread:.2f} | {risk} | {frequencies} |")
            if task == "PD/HC" and name == "L4":
                risks.append((criterion, spread, mean(rows, "log_loss")))

    lines.extend(["", "## Chọn C theo log-loss", "",
                  "| Task | So sánh | Δ BA (điểm) | CI 95% | CI 97,5% |",
                  "|---|---|---:|---|---|"])

    def append(task, name, record, adjusted=False):
        lines.append(f"| {task} | {name} | {100*record['delta_ba']:+.2f} | "
                     f"{interval(record['interval_95'])} | {interval(record['interval_975']) if adjusted else '—'} |")

    for task in folds:
        mode = "selection" if task == "PD/HC" else "native"
        subjects = manifest[task]["labels"]
        prefix = f"{task}|{mode}|"
        pool = {key.removeprefix(prefix): values for key, values in models.items() if key.startswith(prefix)}
        record = comparisons["selection"][task] = {}
        for name, outcomes in sorted(pool.items()):
            if name == "log trace":
                continue
            diff = paired_ba((outcomes["log_loss"], outcomes["ba"]), (1, -1), subjects)
            record[f"{name} log-loss − BA"] = diff
            append(task, f"{name} log-loss − BA", diff)
        correlation = ("L1s+Rs", "L1s") if task == "PD/HC" else ("L1+R", "L1")
        for a, b in (("L4", "L1"), correlation):
            for criterion in ("ba", "log_loss"):
                name = f"{a} − {b}, {criterion}"
                diff = paired_ba((pool[a][criterion], pool[b][criterion]), (1, -1), subjects)
                record[name] = diff
                append(task, name, diff, task != "AD/FTD")
        shrink = paired_ba((pool["L4"]["log_loss"], pool["L1"]["log_loss"], pool["L4"]["ba"], pool["L1"]["ba"]),
                          (1, -1, -1, 1), subjects)
        record["change in L4 minus L1"] = shrink
        append(task, "Thay đổi L4 − L1 khi đổi tiêu chí", shrink)
    metrics = {criterion: (iqr, loss) for criterion, iqr, loss in risks}
    delta = comparisons["selection"]["PD/HC"]["change in L4 minus L1"]
    if metrics["log_loss"][0] < metrics["ba"][0] and delta["delta_ba"] > 0:
        summary = "Cả hai ước lượng điểm đi theo dự đoán ghi trước."
    elif metrics["log_loss"][0] < metrics["ba"][0]:
        summary = "C tập trung hơn, còn chênh lệch BA L4 − L1 chưa thu hẹp theo ước lượng điểm."
    else:
        summary = "IQR của C chưa giảm theo dự đoán ghi trước."
    lines.extend(["", f"Ở PD/HC, IQR log₁₀(C) của L4 đổi từ {metrics['ba'][0]:.2f} sang "
                  f"{metrics['log_loss'][0]:.2f}. Log-loss ngoài mẫu đổi từ {metrics['ba'][1]:.3f} "
                  f"sang {metrics['log_loss'][1]:.3f}. {summary}", "",
                  "## Đồng bộ tiền xử lý ds004504", "",
                  f"Ánh xạ thứ tự {', '.join(handling['channels'])}. Mỗi người dùng 10 epoch, 4 giây mỗi epoch. "
                  "Average projection giữ Butterworth và biên dải ds004504. Biến thể FIR đổi filter bank sau settling, "
                  "giữ resampling và cửa sổ của ds004504. Cohort ds004504 mắt nhắm, cohort PD mắt mở.", "",
                  "| Task | Đối chứng | Δ BA (điểm) | CI 95% | CI 97,5% |", "|---|---|---:|---|---|"])
    for task in ("AD/FTD/HC", "AD/FTD"):
        subjects = manifest[task]["labels"]
        native = {branch: models[f"{task}|native|{branch}"]["log_loss"] for branch in ("L4", "L1")}
        record = comparisons["harmonization"][task] = {}
        for mode in ("average_projection", "average_projection_fir"):
            matched = {branch: models[f"{task}|{mode}|{branch}"]["log_loss"] for branch in native}
            d = paired_ba((matched["L4"], matched["L1"], native["L4"], native["L1"]), (1, -1, -1, 1), subjects)
            record[mode] = d
            append(task, f"{mode}, hiệu của hiệu", d)
        for mode in ("native", "average_projection", "average_projection_fir"):
            base = models[f"{task}|{mode}|L4"]["log_loss"]
            for branch in ("L1", "log trace", *(f"AIRM λ={v}" for v in SETTINGS["shrinkage"])):
                rows = models[f"{task}|{mode}|{branch}"]["log_loss"]
                diff = paired_ba((rows, base), (1, -1), subjects)
                record[f"{mode}|{branch} − L4"] = diff
                append(task, f"{mode}, {branch} − L4", diff)

    lines.extend(["", "| Pipeline | λ | n | Median trị riêng nhỏ nhất | Median số điều kiện |",
                  "|---|---|---:|---|---|"])
    for mode, table in spectra.items():
        for name, item in table.items():
            eig = ", ".join(f"{val:.3g}" for val in item["median_min_eigenvalue_by_band"])
            cond = ", ".join(f"{val:.3g}" for val in item["median_condition_by_band"])
            lines.append(f"| {mode} | {name} | {item['subjects']} | {eig} | {cond} |")
    primary = comparisons["harmonization"]["AD/FTD/HC"]["average_projection"]
    lines.extend(["", "Phổ theo thứ tự delta, theta, alpha, beta. Phân tích FIR thay cả kiểu lọc và biên dải.",
                  f"Đối chứng chính cho hiệu của hiệu {100*primary['delta_ba']:+.2f} điểm, "
                  f"CI 95% {interval(primary['interval_95'])}. Không quy chênh lệch giữa cohort cho bệnh từ thiết kế này.", "",
                  "## Phạm vi và tính toàn vẹn", "",
                  f"Tính lại độc lập {count} dòng model–fold, đối chiếu fold với các manifest khóa.",
                  "Mlinarič giữ AUC LOSO gốc đã lưu 0,318 làm kết quả tái lập đại diện. Hai lượt lịch sử "
                  "0,429 và 0,477 chỉ là chẩn đoán cơ chế. Không có lượt fit mới cho Mlinarič trong FE-P2."])
    write_json(OUT / "contrasts.json", comparisons)
    (REPORT / "tong_hop.md").write_text("\n".join(lines) + "\n")
    registration = read_json(OUT / "registration.json")
    assert_snapshot(registration["sha256"])
    hashes = snapshot([CONFIG, *ROOT.glob("scripts/*fe_p2.py"), *REPORT.glob("*.md"),
                       *[path for path in OUT.glob("*.json") if path.name != "manifest.json"]])
    write_json(OUT / "manifest.json", {**registration, "sha256": hashes, "verified_model_fold_rows": count,
                                     "branches_by_task": dict(actual_counts)})
    assert_snapshot(hashes)
    print(f"Verified {count} model-fold rows.")


if __name__ == "__main__":
    with frozen():
        main()
