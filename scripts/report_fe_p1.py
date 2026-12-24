#!/usr/bin/env python3
"""Independently verify FE-P1 artifacts and render a progress or final report."""

from collections import Counter
import csv

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

from reports.fe_p0.verify_and_report import repeated_mean, summary_row, verify_rows, interval
from scripts.run_fe_p1 import CONFIG, OUT, REPORT, ROOT, TASKS, guard, read_json, write_json
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot


def metric(rows, name):
    return repeated_mean(rows, lambda row: row["metrics"][name])


def grid_report(lines):
    count = 0
    for stage in ("initial", "expanded"):
        path = OUT / f"grid_{stage}.json"
        if not path.exists():
            continue
        lines.extend(["", f"## Lưới C · {stage}", "",
                      "| Task | Nhánh | BA | AUC | Log-loss | Macro-F1 | Recall | Số chiều | C × số fold |",
                      "|---|---|---:|---:|---:|---:|---|---:|---|"])
        for task, entry in read_json(path).items():
            for name, rows in entry["models"].items():
                count += verify_rows(task, rows, entry["fold_manifest"])
                lines.append(summary_row(task, name, rows))
        lines.extend(["", "| Task | Nhánh | Chạm biên dưới | Chạm biên trên |",
                      "|---|---|---:|---:|"])
        for task, entry in read_json(path).items():
            low, high = entry["grid"][0], entry["grid"][-1]
            for name, rows in entry["models"].items():
                a, b = (sum(r["C"] == edge for r in rows) for edge in (low, high))
                lines.append(f"| {task} | {name} | {a}/{len(rows)} ({a/len(rows):.0%}) | "
                             f"{b}/{len(rows)} ({b/len(rows):.0%}) |")
        lines.extend(["", "| Task | Đối chứng | Δ BA (điểm) | CI 95% | CI 97,5% |",
                      "|---|---|---:|---|---|"])
        for task, entry in read_json(path).items():
            comparisons = {**entry["contrasts"], **{f"{k} mới − gốc": v for k, v in entry["new_minus_original"].items()}}
            for name, change in comparisons.items():
                adjusted = interval(change["interval_975"]) if "interval_975" in change else "—"
                lines.append(f"| {task} | {name} | {100*change['delta_ba']:+.2f} | "
                             f"{interval(change['interval_95'])} | {adjusted} |")
    return count


def spectrum_report(lines):
    count = 0
    path = OUT / "spectrum.json"
    if not path.exists():
        return count
    lines.extend(["", "## Đơn vị V² và µV²", "",
                  "| Task | Lệch mean tương đối tối đa | Lệch tangent tối đa | Lệch xác suất tối đa | Cảnh báo mean V² / µV² | Cảnh báo reference V² / µV² |",
                  "|---|---:|---:|---:|---|---|"])
    tasks = read_json(path)
    for task, entry in tasks.items():
        unit = entry["unit"]
        for rows in unit["models"].values():
            count += verify_rows(task, rows, entry["fold_manifest"])
        warnings = " / ".join("/".join(map(str, diag["not_converged_by_band"]))
                              for diag in unit["diagnostics"].values())
        references = []
        for rows in unit["models"].values():
            outer = np.sum([row["spectral_diagnostic"]["reference_warnings_by_band"] for row in rows], axis=0)
            inner = np.sum([row["spectral_diagnostic"]["inner_reference_warnings_by_band"] for row in rows], axis=(0, 1))
            references.append(f"{inner.tolist()} inner, {outer.tolist()} outer")
        lines.append(f"| {task} | {unit['max_relative_mean_difference']:.3g} | {unit['max_tangent_difference']:.3g} | "
                     f"{unit['max_probability_difference']:.3g} | {warnings} | {' / '.join(references)} |")
    lines.extend(["", "## Shrinkage", "",
                  "| Task | Metric | λ | BA | Log-loss | Tỷ phần chuẩn bình phương ở hướng nhỏ | λ được chọn | Δ BA so với LW và CI 95% |",
                  "|---|---|---|---:|---:|---:|---|---|"])
    for task, entry in tasks.items():
        for geometry, fits in entry["models"].items():
            for name, rows in fits.items():
                count += verify_rows(task, rows, entry["fold_manifest"])
                spectrum = [band["median_tangent_fraction"] for row in rows
                            for band in row.get("spectral_diagnostic", {}).get("bands", ())]
                fraction = f"{np.median(spectrum):.3f}" if spectrum else "—"
                counts = ", ".join(f"{key} × {n}" for key, n in Counter(row["shrinkage"] for row in rows).items())
                delta = entry["contrasts"][geometry].get(name)
                contrast = (f"{100*delta['delta_ba']:+.2f} {interval(delta['interval_95'])}" if delta else "—")
                lines.append(f"| {task} | {geometry} | {name} | {metric(rows, 'ba'):.3f} | "
                             f"{metric(rows, 'log_loss'):.3f} | {fraction} | {counts} | {contrast} |")
    lines.extend(["", "### Chẩn đoán phổ và độ ổn định λ", "",
                  "Các vector theo thứ tự delta, theta, alpha, beta.", "",
                  "| Task | λ | Median trị riêng nhỏ nhất (µV²) | Median số điều kiện |",
                  "|---|---|---|---|"])
    for task, entry in tasks.items():
        for name, values in entry.get("epoch_spectrum_uV2", {}).items():
            eig = ", ".join(f"{value:.3g}" for value in values["median_min_eigenvalue_by_band"])
            cond = ", ".join(f"{value:.3g}" for value in values["median_condition_by_band"])
            lines.append(f"| {task} | {name} | {eig} | {cond} |")
    lines.append("")
    for task, entry in tasks.items():
        for geometry, fits in entry["models"].items():
            selected = fits["selected"]
            by_repeat = [f"{i+1} ({', '.join(f'{k} × {n}' for k, n in sorted(Counter(row['shrinkage'] for row in selected if row['repeat'] == i).items()))})"
                         for i in sorted({row["repeat"] for row in selected})]
            lines.append(f"- {task}, {geometry}, λ được chọn theo repeat — {', '.join(by_repeat)}.")
    if "PD/HC" in tasks:
        fits = tasks["PD/HC"]["models"]
        grid = ("0.05", "0.1", "0.2")
        a = [metric(fits["AIRM"][name], "ba") for name in grid]
        loss = [metric(fits["AIRM"][name], "log_loss") for name in grid]
        decrease = a == sorted(a) and loss == sorted(loss, reverse=True)
        fraction = [float(np.median([band["median_tangent_fraction"] for row in fits["AIRM"][name]
                                   for band in row["spectral_diagnostic"]["bands"]])) for name in grid]
        le = [metric(fits["Log-Euclidean"][name], "ba") for name in grid]
        le_loss = [metric(fits["Log-Euclidean"][name], "log_loss") for name in grid]
        lines.extend(["", f"PD, từ λ = 0,05 đến 0,20, BA AIRM {'và log-loss cùng đi theo' if decrease else 'và log-loss thiếu xu hướng đồng thời theo'} "
                      "chiều dự đoán. "
                      f"Tỷ phần chuẩn tangent ở hướng nhỏ lần lượt là {', '.join(f'{v:.3f}' for v in fraction)}. "
                      f"BA Log-Euclidean lần lượt là {', '.join(f'{v:.3f}' for v in le)}, log-loss là "
                      f"{', '.join(f'{v:.3f}' for v in le_loss)}. Các so sánh shrinkage là khám phá."])
        maximum = tasks["PD/HC"]["contrasts"]["AIRM"]["0.2"]
        le_maximum = tasks["PD/HC"]["contrasts"]["Log-Euclidean"]["0.2"]
        lines.append(f"So với LW, λ=0,20 đổi BA AIRM {maximum['delta_ba']*100:+.2f} điểm, "
                     f"CI 95% {interval(maximum['interval_95'])}, và đổi BA Log-Euclidean "
                     f"{le_maximum['delta_ba']*100:+.2f} điểm, CI 95% {interval(le_maximum['interval_95'])}. "
                     "Trên PD, thay đổi ước lượng điểm về BA lớn hơn ở AIRM, còn log-loss cũng thay đổi ở Log-Euclidean. "
                     "Mẫu hình phù hợp với sự đóng góp của các hướng riêng nhỏ, với độ bất định còn lớn khi phân biệt hai cơ chế.")
    return count


def stack_report(lines):
    base = OUT / "mlinaric"
    if not base.exists():
        return 0
    lines.extend(["", "## Mlinarič", "",
                  "| Giao thức | Biến thể | Số repeat | AUC trung bình |",
                  "|---|---|---:|---:|"])
    n = 0
    protocols = {}
    real_scores = {}
    for name in ["loso", "stratified", *sorted(p.name for p in base.glob("null_[0-9][0-9][0-9]") if p.is_dir())]:
        summary = base / f"{name}_summary.json"
        if not summary.exists():
            continue
        plan = read_json(base / name / "plan.json")
        pairs = {kind: {} for kind in plan[0]["kinds"]}
        for spec in plan:
            fold = read_json(base / name / f"fold_{spec['index']:03}.json")
            assert all(fold[key] == value for key, value in spec.items())
            held = set(fold["held"])
            train = set(fold["train"])
            assert held.isdisjoint(train) and train | held == set(fold["labels"])
            inner = [key for split in fold["inner_test"] for key in split]
            assert len(inner) == len(set(inner)) == len(train) and set(inner) == train
            for kind, predictions in fold["predictions"].items():
                assert {p["subject"] for p in predictions} == held
                assert len(predictions) == len(held)
                for p in predictions:
                    assert p["y_true"] == fold["labels"][p["subject"]]
                    assert 0 <= p["p_ftd"] <= 1
                pairs[kind].setdefault(fold["repeat"], []).extend(predictions)
                n += len(predictions)
        record = read_json(summary)
        protocols[name] = record
        for kind, repetitions in pairs.items():
            scores = []
            if name in {"loso", "stratified"} and kind == "original":
                real_scores[name] = [sorted(rows, key=lambda r: r["subject"]) for rows in repetitions.values()]
            for repeat, predictions in sorted(repetitions.items()):
                assert len(predictions) == len({p["subject"] for p in predictions}) == 59
                y = np.asarray([p["y_true"] for p in predictions])
                score = np.asarray([p["p_ftd"] for p in predictions])
                predicted = score >= .5
                calculated = {"roc_auc": roc_auc_score(y, score), "accuracy": accuracy_score(y, predicted),
                              "sensitivity_ftd": recall_score(y, predicted, pos_label=1),
                              "specificity_ad": recall_score(y, predicted, pos_label=0),
                              "f1_ftd": f1_score(y, predicted)}
                for key, value in calculated.items():
                    np.testing.assert_allclose(value, record[kind]["repeats"][repeat][key], atol=1e-14)
                scores.append(calculated["roc_auc"])
            np.testing.assert_allclose(np.mean(scores), record[kind]["mean_auc"], atol=1e-14)
            lines.append(f"| {name} | {kind} | {len(scores)} | {np.mean(scores):.4f} |")
    if (base / "intercept_only.json").exists():
        intercept = read_json(base / "intercept_only.json")
        assert intercept["native_auc"] == 0 and intercept["balanced_auc"] == 0.5
        lines.extend(["", "Intercept-only LOSO cho AUC 0 ở bản gốc và 0,5 ở bản cân bằng."])
    if "loso" in real_scores:
        previous_path = ROOT / "mlinaric2026/results/stack_subject_predictions.csv"
        with previous_path.open(newline="") as stream:
            reference = {row["subject"]: row for row in csv.DictReader(stream)}
        current = real_scores["loso"][0]
        assert {row["subject"] for row in current} == set(reference)
        assert all(row["y_true"] == int(reference[row["subject"]]["y_true"]) for row in current)
        probability_difference = max(abs(row["p_ftd"] - float(reference[row["subject"]]["p_ftd"])) for row in current)
        features_differ = sum(row["features"] != reference[row["subject"]]["selected_features"].split(";")
                              for row in current)
        lines.append(f"Đối chiếu stack LOSO lịch sử trên 59 người, sai khác xác suất tối đa "
                     f"{probability_difference:.3g}, số danh sách feature khác {features_differ}.")
    if {"loso", "stratified"} <= protocols.keys():
        delta = protocols["stratified"]["original"]["mean_auc"] - protocols["loso"]["original"]["mean_auc"]
        y = np.asarray([row["y_true"] for row in real_scores["loso"][0]])
        ids = [row["subject"] for row in real_scores["loso"][0]]
        for rows in real_scores["stratified"]:
            assert [row["subject"] for row in rows] == ids
            assert [row["y_true"] for row in rows] == y.tolist()
        baseline = np.asarray([row["p_ftd"] for row in real_scores["loso"][0]])
        stratified = np.asarray([[row["p_ftd"] for row in rows] for rows in real_scores["stratified"]])
        weights = np.random.default_rng(20260101).exponential(size=(2000, len(y)))

        def weighted_auc(scores):
            cases, controls = scores[y == 1], scores[y == 0]
            wins = (cases[:, None] > controls).astype(float) + 0.5 * (cases[:, None] == controls)
            a, b = weights[:, y == 1], weights[:, y == 0]
            return np.sum((a @ wins) * b, axis=1) / (a.sum(axis=1) * b.sum(axis=1))

        contrast = np.mean([weighted_auc(scores) for scores in stratified], axis=0) - weighted_auc(baseline)
        ci = np.quantile(contrast, (0.025, 0.975))
        aucs = [r["roc_auc"] for r in protocols["stratified"]["original"]["repeats"]]
        lines.append(f"Benchmark phân tầng 10×5 thay đổi AUC {delta:+.4f} so với LOSO của stack gốc, "
                     f"CI ghép cặp 95% [{ci[0]:+.4f}, {ci[1]:+.4f}]. AUC theo repeat từ {min(aucs):.4f} đến "
                     f"{max(aucs):.4f}. CI có điều kiện trên dự đoán đã fit. Hai giao thức có kích thước tập train khác nhau.")
    if (base / "null_summary.json").exists():
        record = read_json(base / "null_summary.json")
        lines.extend(["", "| Null | n | AUC mean | Median | P2,5–P97,5 | MCSE |",
                      "|---|---:|---:|---:|---|---:|"])
        for kind in ("original", "balanced"):
            item = record[kind]
            lines.append(f"| {kind} | {len(item['aucs'])} | {item['mean']:.4f} | {item['median']:.4f} | "
                         f"{item['quantiles'][0]:.4f}–{item['quantiles'][1]:.4f} | {item['mcse']:.4f} |")
        design = read_json(base / "null_design.json")
        lines.append(f"Pilot mất {design['pilot_seconds']:.1f} giây. Kế hoạch chốt {design['permutations']} "
                     "hoán vị theo thời gian chạy. Các phân vị chỉ mô tả mẫu hoán vị nhỏ.")
        item = record["paired_balanced_minus_original"]
        lines.append(f"Δ AUC null ghép cặp của balanced so với gốc là {item['mean']:+.4f}, MCSE {item['mcse']:.4f}.")
    return n


def report():
    lines = ["# FE-P1", "", "Kết quả độ nhạy trên các cohort đã phân tích. CI ghép cặp dùng cùng trọng số theo người qua mô hình và repeat, có điều kiện trên dự đoán đã fit. Các fold lặp dùng tập train chồng lấn.", "",
             "So sánh chính dùng CI 97,5% theo từng cohort. Những phân tích shrinkage và Mlinarič là phân tích cơ chế."]
    decision = OUT / "grid_decision.json"
    if decision.exists():
        grid = read_json(decision)
        stage = "expanded" if grid["lower"] or grid["upper"] else "initial"
        primary = read_json(OUT / f"grid_{stage}.json")
        lines.extend(["", "## Kết quả chính trên lưới cuối", "",
                      "| Task | Đối chứng | Δ BA (điểm) | CI 97,5% | Hướng theo quy tắc đăng ký |",
                      "|---|---|---:|---|---|"])
        for task in ("PD/HC", "AD/FTD/HC"):
            for name, change in primary[task]["contrasts"].items():
                low, high = change["interval_975"]
                verdict = "Cải thiện" if low > 0 else "Suy giảm" if high < 0 else "Chưa xác định"
                lines.append(f"| {task} | {name} | {100*change['delta_ba']:+.2f} | {interval((low, high))} | {verdict} |")
        lines.extend(["", f"Lưới cuối gồm {grid['final_grid']}. Kết luận chung theo quy tắc liên hợp chỉ áp dụng "
                      "khi cả hai cohort loại 0 theo cùng hướng cho cùng một đối chứng.",
                      "Cách diễn đạt cho bài báo với các cohort đã xem. Log-variance cho BA cao hơn tangent đầy đủ "
                      "ở PD/HC trên lưới cuối. Ở dementia ba lớp, ước lượng điểm nghiêng về tangent và việc bổ sung "
                      "correlation, với CI hiệu chỉnh còn chứa 0. Hai cohort chưa cho bằng chứng chung về lợi ích "
                      "của biểu diễn không gian."])
    rows = grid_report(lines) + spectrum_report(lines)
    predictions = stack_report(lines)
    completed = {
        "B0 replay": (OUT / "replay.json").exists(),
        "Lưới C": (OUT / "grid_decision.json").exists(),
        "Shrinkage và đơn vị": (OUT / "spectrum.json").exists() and set(read_json(OUT / "spectrum.json")) == set(TASKS),
        "Mlinarič nhãn thật": all((OUT / "mlinaric" / f"{name}_summary.json").exists() for name in ("loso", "stratified")),
        "Mlinarič null": False,
    }
    design = OUT / "mlinaric/null_design.json"
    null = OUT / "mlinaric/null_summary.json"
    if design.exists() and null.exists():
        completed["Mlinarič null"] = len(read_json(null)["original"]["aucs"]) == read_json(design)["permutations"]
    lines.extend(["", "## Xác minh và phạm vi", "",
                  *[f"- {name} · {'hoàn tất' if done else 'đang thực hiện'}" for name, done in completed.items()],
                  f"- Đã kiểm tra {rows} dòng model-fold FE và {predictions} dự đoán Mlinarič cấp người.",
                  "- FE-P1 giữ số epoch theo B0. Phân tích tăng thời lượng kết thúc ở FE-P0. L0/L0s variance thực nghiệm được đánh dấu là hậu kiểm FE-P0.",
                  "- Chỉ số nhận diện ở FE-P0 là tương quan cùng người trừ tương quan khác người.",
                  "- Các nhánh Mlinarič dùng benchmark phân tầng và dữ liệu hoán vị để kiểm tra cơ chế tỷ lệ lớp. Báo kèm sai số Monte Carlo trước khi diễn giải."])
    target = REPORT / "tong_hop.md"
    target.write_text("\n".join(lines) + "\n")
    files = [CONFIG, *[ROOT / "scripts" / name for name in
                      ("run_fe_p1.py", "run_fe_p1_mlinaric.py", "fe_p1_fast_stack.py", "report_fe_p1.py")],
             ROOT / "tests/test_fe_p1.py", *REPORT.glob("*.md"), *[p for p in OUT.rglob("*.json") if p.name != "manifest.json"]]
    info = read_json(OUT / "registration.json")
    info.update({"sha256": snapshot(files), "verified_model_fold_rows": rows,
                 "verified_mlinaric_predictions": predictions, "completed": completed})
    write_json(OUT / "manifest.json", info)
    assert_snapshot(info["sha256"])
    print(f"Verified {rows} FE rows and {predictions} Mlinarič subject predictions.")


if __name__ == "__main__":
    with guard():
        report()
