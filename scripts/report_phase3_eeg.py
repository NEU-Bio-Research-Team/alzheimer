"""Verify P3 saved predictions, publish Vietnamese summaries and hash new artifacts."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error,
                             r2_score, recall_score, roc_auc_score)
from scripts.run_dispersion_followup import read_json
from scripts.run_phase0_p0 import write_json
from scripts.run_phase3_eeg import clean_folds
from scripts.run_phase2_pd_b2 import assert_snapshot

RESULT=ROOT/"results/p3"
REPORT=ROOT/"reports/p3"


def verify_models(models, splits, regression=False):
    count=0
    for model in models.values():
        for row, split in zip(model["folds"],splits,strict=True):
            assert (row["repeat"],row["fold"],row["test_subjects"]) == (split["repeat"],split["fold"],split["test"])
            assert len(row["y_true"])==len(row["test_subjects"])==len(row["y_pred"])
            train,test=set(split["train"]),set(split["test"])
            assert not train & test
            for inner in split["inner"]:
                a,b=set(inner["train"]),set(inner["test"])
                assert a|b==train and not a&b
            y,p=row["y_true"],row["y_pred"]
            if regression:
                expected=[mean_absolute_error(y,p),r2_score(y,p),spearmanr(y,p).statistic]
                actual=[row["mae"],row["r2"],row["spearman"]]
            else:
                expected=[balanced_accuracy_score(y,p),f1_score(y,p,average="macro")]
                actual=[row["ba"],row["macro_f1"]]
                classes=sorted(set(y))
                expected.extend(recall_score(y,p,labels=classes,average=None))
                actual.extend(row["recall"][str(c)] for c in classes)
                probability=np.asarray(row["class_probabilities"])
                assert np.isfinite(probability).all()
                np.testing.assert_allclose(probability.sum(axis=1),1,atol=1e-12)
                if "auc" in row:
                    expected.append(roc_auc_score(y,probability[:,1]))
                    actual.append(row["auc"])
            np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
            count+=1
    return count


def contrast_text(row):
    lo,hi=row["interval"]
    return f"{row['delta_ba']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def report():
    assert_snapshot(read_json(ROOT/"manifests/dispersion_followup_freeze.json")["sha256"])
    assert_snapshot(read_json(ROOT/"manifests/pd_primary_model_decision.json")["sha256"])
    pd_run,ad_run,psd=(read_json(RESULT/f"{key}.json") for key in ("pd","ad","pd_psd"))
    pd_bands,ad_bands=(read_json(RESULT/f"{key}_bands.json") for key in ("pd","ad"))
    tasks=[
        ("PD/HC",pd_run["classification"],{0:"HC",1:"PD"}),
        ("AD/FTD/HC",ad_run["AD_FTD_HC"],{0:"AD",1:"FTD",2:"HC"}),
        ("AD/FTD",ad_run["AD_FTD"],{0:"AD",1:"FTD"}),
    ]
    count=sum(verify_models(run["models"],run["split_manifest"]) for _,run,_ in tasks)
    count+=verify_models(psd["summaries"],psd["split_manifest"])
    count+=verify_models(pd_run["PD_MoCA_ge_26"]["models"],pd_run["PD_MoCA_ge_26"]["split_manifest"])
    for artifact in (pd_bands,ad_bands):
        count+=sum(verify_models(run["models"],run["splits"]) for run in artifact.values())
    prior_pd=read_json(ROOT/"results/p1_pd_b0_ds004584.json")["folds"]
    prior_ad=read_json(ROOT/"results/ds004504_b0_b2_dispersion.json")
    reproducibility={}
    for (name,run,_),previous in zip(tasks,(prior_pd,prior_ad["AD/FTD/HC"]["B0"],prior_ad["AD/FTD"]["B0"])):
        for current,old in zip(run["models"]["B"]["folds"],previous,strict=True):
            assert current["test_subjects"]==old["test_subjects"]
            assert current["y_pred"]==old["y_pred"] and current["setting"]==old["C"]
            probs = old.get("class_probabilities")
            if probs is None:
                p=np.asarray(old["pd_probability"])
                probs=np.column_stack((1-p,p))
            np.testing.assert_array_equal(current["class_probabilities"],probs)
        reproducibility[name]={"max_abs_probability_difference":0,"label_mismatches":0,"C_mismatches":0}
    lines=[
        "# EEG P3 · Giá trị dự đoán bổ sung ngoài tuổi và giới","",
        "P3 là phân tích khám phá trên dữ liệu đã xem. A dùng tuổi và giới, B dùng EEG B0, C kết hợp cả hai. "
        "Giữ nguyên cohort, epoch, QC và folds của B0. Không có người bị loại vì thiếu tuổi/giới trong ba phép so sánh chính.",
        "", "## So sánh chính C − A", "",
        "| Đoàn hệ | N | A BA | B BA | C BA | C − A [95%] | B − A [95%] |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for name,run,_ in tasks:
        m=run["models"]
        lines.append(f"| {name} | {run['n']} | {m['A']['mean']['ba']:.4f} | {m['B']['mean']['ba']:.4f} | {m['C']['mean']['ba']:.4f} | "
                     f"{contrast_text(run['contrasts']['C-A'])} | {contrast_text(run['contrasts']['B-A'])} |")
    lines.extend(["","Tín hiệu bổ sung quan sát được ở AD/FTD/HC. Khoảng còn bao gồm 0 ở PD/HC và AD/FTD. "
                  "Dùng cùng một trọng số bootstrap theo subject qua các repeat và cả hai mô hình, "
                  "tính recall cân bằng lớp trong từng fold rồi lấy trung bình. Khoảng 95% có điều kiện trên "
                  "dự đoán đã fit và chưa bao quát toàn bộ bất định huấn luyện. Không dùng t-test trên fold lặp.",""])
    for name,run,names in tasks:
        lines.extend([f"### {name}","","| Nhánh | BA | Macro-F1 | Recall theo nhóm | AUC nếu nhị phân |",
                      "|---|---:|---:|---|---:|"])
        for model,value in run["models"].items():
            m=value["mean"]
            recalls=", ".join(f"{label} {m[f'recall_{code}']:.4f}" for code,label in names.items())
            auc=f"{m['auc']:.4f}" if "auc" in m else "—"
            lines.append(f"| {model} | {m['ba']:.4f} | {m['macro_f1']:.4f} | {recalls} | {auc} |")
        lines.extend(["",f"Độ nhạy tuổi bậc hai, C − A {contrast_text(run['contrasts']['C_quadratic-A_quadratic'])}.",""])
    lines.extend(["## Chọn mẫu và QC ở PD","",
                  "| Nhóm | Trạng thái | n | Tuổi TB (thiếu) | Giới | MoCA TB (thiếu) | Epoch bị loại |",
                  "|---|---|---:|---|---|---|---|"])
    for row in pd_run["selection_qc"]:
        sex="; ".join(f"{k} {v}" for k,v in row["sex"].items())
        lines.append(f"| {row['group']} | {'giữ' if row['retained'] else 'loại'} | {row['n']} | "
                     f"{row['age']['mean']:.2f} ({row['age']['missing']}) | {sex} | {row['moca']['mean']:.2f} ({row['moca']['missing']}) | "
                     f"{row['rejected']}/{row['candidate_epochs']} ({row['rejection_rate']:.1%}) |")
    alt=pd_run["alternative_QC"]
    lines.extend(["",f"Sau khi thêm thống kê QC vào covariates, C_QC − A_QC là "
                  f"{contrast_text(pd_run['classification']['contrasts']['C_QC-A_QC'])}.",
                  f"Độ nhạy ngưỡng 125 µV giữ {alt['n']}/116 người (PD {alt['counts']['1']}, HC {alt['counts']['0']}); "
                  f"chênh BA strict − gốc trên cùng người là {contrast_text(alt['contrast'])}. "
                  "Dùng lại covariance của epoch đã hợp lệ ở ngưỡng gốc, chọn lại 10 epoch trải đều qua các epoch đáp ứng ngưỡng chặt. "
                  "Bất kỳ diễn giải nào đều có điều kiện trên nhóm giữ lại. ds004504 giữ đủ người và áp dụng chính sách artifact gốc.","",
                  "## Dự đoán điểm nhận thức", "",
                  "| Target | N | Baseline MAE / R² / Spearman | Thêm EEG MAE / R² / Spearman |",
                  "|---|---:|---|---|"])
    for target,data in (("MoCA",pd_run["MoCA"]),("MMSE",ad_run["MMSE"])):
        count+=verify_models(data["models"],data["splits"],True)
        values=[" / ".join(f"{m['mean'][k]:.3f}" for k in ("mae","r2","spearman")) for m in data["models"].values()]
        lines.append(f"| {target} | {data['n']} | {values[0]} | {values[1]} |")
    for target,data in (("MoCA",pd_run["MoCA"]),("MMSE",ad_run["MMSE"])):
        d=data["distribution"]
        lines.extend(["",f"{target} có {data['missing_in_eligible']} điểm thiếu sau điều kiện cohort/covariate, "
                      f"TB {d['mean']:.2f}, SD {d['std']:.2f}, khoảng {d['min']:g}–{d['max']:g}, "
                      f"{data['max_30']} người đạt trần 30."])
    lines.extend(["","MMSE điều chỉnh thêm nhóm AD/FTD đã biết. Kết quả dùng MAE, R² và Spearman tính theo fold ngoài "
                  "rồi trung bình theo repeat. R² âm cho thấy suy giảm so với mốc trung bình của fold kiểm tra.","",
                  "## PSD và các kiểm tra khám phá", ""])
    quality=list(psd["quality"].values())
    lines.append(f"PD PSD Welch có bước 0,25 Hz, fit 2–40 Hz; median R² = {np.median([r['r2'] for r in quality]):.3f}. "
                 f"Thiếu đỉnh alpha ở {sum(not r['alpha_peak'] for r in quality)}/116 và beta ở "
                 f"{sum(not r['beta_peak'] for r in quality)}/116. Độ nhạy fixed power + xấp xỉ periodic/aperiodic − fixed power "
                 f"là {contrast_text(psd['contrast'])}. Đây là fit nền Huber và peak phần dư, chưa phải phân rã phổ lâm sàng.")
    sub=pd_run["PD_MoCA_ge_26"]
    lines.extend(["",f"PD MoCA ≥26 đối chiếu HC có {sub['n']} người (PD {sub['counts']['1']}, HC {sub['counts']['0']}). "
                  f"C − A = {contrast_text(sub['contrasts']['C-A'])}. "
                  "Chọn mẫu theo MoCA thay đổi thành phần cohort và độ chính xác. Kết quả chưa xác lập EEG chỉ phản ánh nhận thức.","",
                  "| Task | Bỏ alpha − B0 | Bỏ beta − B0 |","|---|---|---|"])
    for artifact in (pd_bands,ad_bands):
        for name,item in artifact.items():
            lines.append(f"| {name if name!='classification' else 'PD/HC'} | {contrast_text(item['contrasts']['without_alpha'])} | "
                         f"{contrast_text(item['contrasts']['without_beta'])} |")
    original=alt["models"]
    strict_ids={key for row in original["strict_QC"]["folds"] for key in row["test_subjects"]}
    restricted=clean_folds(pd_run["classification"]["split_manifest"],strict_ids)
    if "split_manifest" not in alt:
        alt["split_manifest"]=restricted
        write_json(RESULT/"pd.json",pd_run)
    assert alt["split_manifest"]==restricted
    count+=verify_models(original,restricted)
    pd_meta=pd.read_csv(ROOT/"data/raw/ds004584/participants.tsv",sep="\t").set_index("participant_id")
    first=[row for row in sub["models"]["A"]["folds"] if row["repeat"]==0]
    age_groups={label:pd_meta.loc[[key for row in first
                    for key,y in zip(row["test_subjects"],row["y_true"]) if y==label],"AGE"]
                for label in (0,1)}
    lines.extend(["",f"Tuổi ở đối chứng MoCA: PD {age_groups[1].mean():.2f} ± {age_groups[1].std():.2f} "
                  f"so với HC {age_groups[0].mean():.2f} ± {age_groups[0].std():.2f} tuổi. "
                  "Chỉ PD được lọc theo mốc 26. Mốc này định nghĩa nhóm thăm dò, không xác nhận chẩn đoán nhận thức."])
    ad_meta=pd.read_csv(ROOT/"data/01_raw/ds004504/participants.tsv",sep="\t")
    lines.extend(["", "## Metadata ds004504 trước/sau QC", "",
                  "| Nhóm | n trước/sau | Tuổi TB ± SD (thiếu) | Giới (thiếu) | MMSE TB (thiếu) |",
                  "|---|---:|---|---|---|"])
    for code,frame in ad_meta.groupby("Group"):
        n=len(frame)
        lines.append(f"| {code} | {n}/{n} | {frame.Age.mean():.2f} ± {frame.Age.std():.2f} ({frame.Age.isna().sum()}) | "
                     f"{frame.Gender.value_counts().to_dict()} ({frame.Gender.isna().sum()}) | "
                     f"{frame.MMSE.mean():.2f} ({frame.MMSE.isna().sum()}) |")
    lines.append("\nKhông có nhóm bị loại theo QC hoặc bảng rejection epoch cho pipeline dementia này.")
    lines.extend([
        "", "## Tái lập và trạng thái","",
        f"Tái tính {count} dòng chỉ số cấp fold từ dự đoán đã lưu, kiểm tra vai trò train/test và inner nesting. "
        "Hàm kiểm tra còn đối chiếu B P3 với B0 đã khóa trên ba task: sai khác xác suất tuyệt đối lớn nhất 0, "
        "số nhãn và giá trị C lệch đều 0. Lỗi refit lịch sử ở runner legacy vẫn được giữ trong log và chưa có nguyên nhân xác nhận.",
        "", "Hoàn thành P3.1, P3.2, P3.3, P3.4, P3.5 và ablation bỏ dải. Haufe, MKL và covariance phức vẫn là đề xuất. "
        "Chưa có dữ liệu validation ngoài site. Dữ liệu khóa, QC chính, split và kết quả trước P3 được giữ nguyên.",
        "", "## Đóng góp đề xuất","",
        "Nghiên cứu đánh giá một cách biểu diễn hiệp phương sai theo dải ở cấp người trên hai đoàn hệ EEG nghỉ, với nested CV và các đối chứng ghép cặp. "
        "Dispersion không cho lợi ích nhất quán, còn bằng chứng khám phá cho giá trị EEG ngoài tuổi/giới rõ nhất ở bài toán dementia ba lớp trong mẫu này. "
        "Bất định do chọn mẫu và thiếu validation ngoài site giới hạn kết luận ở mức tín hiệu dự đoán trong đoàn hệ nghiên cứu.",
    ])
    (REPORT/"tong_hop_P3.md").write_text("\n".join(lines)+"\n")
    paths=[*RESULT.glob("*.json"),*REPORT.glob("*.md"),ROOT/"config/phase3_eeg.yaml",
           *ROOT.glob("scripts/run_phase3_*.py"),Path(__file__),ROOT/"tests/test_phase3_eeg.py"]
    manifest={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
              if path.name!="manifest.json"}
    write_json(RESULT/"manifest.json",dict(sha256=manifest,verified_model_fold_rows=count,b0_replay=reproducibility,
                                          seed=pd_run["seed"],versions=pd_run["versions"]))
    print(f"Verified {count} model-fold rows, exact B0 replay on 3 tasks, and frozen hashes.")


if __name__=="__main__":
    report()
