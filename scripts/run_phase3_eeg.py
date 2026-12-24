"""P3 EEG follow-up with protected artifacts and training-only transforms."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hashlib
import importlib.metadata
import json

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.run_dispersion_followup import ad_features, read_json
from scripts.run_phase0_p0 import CONFIG, split_labels, write_json
from scripts.run_phase1_pd_b0 import iter_subject_covariances, validate_folds, qc_by_group
from scripts.run_phase2_pd_b2 import assert_snapshot
from src.phase0_b0 import fit_features, tangent_features, subject_means
from src.phase0_qc import evenly_spaced
from src.phase2_pd_dispersion import paired_ba_interval

OUT = ROOT / "results/p3"
PLAN = yaml.safe_load((ROOT / "config/phase3_eeg.yaml").read_text())
P0 = yaml.safe_load(CONFIG.read_text())


def clean_folds(folds, ids):
    return [{**row, **{k: [x for x in row[k] if x in ids] for k in ("train", "test")},
             "inner": [{k: [x for x in inner[k] if x in ids] for k in ("train", "test")}
                       for inner in row["inner"]]} for row in folds]


def build_features(means, demog, qc, ids, held, branches):
    def rows(mapping, keys):
        return np.stack([mapping[key] for key in keys])
    def scale(a, b):
        fit = StandardScaler().fit(a)
        return fit.transform(a), fit.transform(b)
    needs = set().union(*branches.values())
    parts = {}
    if "eeg" in needs:
        a, b = rows(means, ids), rows(means, held)
        refs, scaler = fit_features(a)
        parts["eeg"] = tuple(scaler.transform(tangent_features(matrix, refs)) for matrix in (a,b))
    if {"demo", "quadratic"} & needs:
        a, b = rows(demog, ids), rows(demog, held)
        parts["demo"] = scale(a,b)
        if "quadratic" in needs:
            center = a[:,0].mean()
            parts["quadratic"] = scale(*[np.column_stack((x,(x[:,0]-center)**2)) for x in (a,b)])
    if "qc" in needs:
        parts["qc"] = scale(rows(qc, ids), rows(qc, held))
    return {branch: [np.column_stack([parts[key][i] for key in keys]) for i in (0,1)]
            for branch, keys in branches.items()}


def nested(labels, means, demog, qc, folds, branches, regression=False):
    grid = PLAN["ridge_alpha" if regression else "classification_C"]
    result = {name: [] for name in branches}
    for fold in folds:
        scores = {name: np.zeros(len(grid)) for name in branches}
        for split in [*fold["inner"], fold]:
            outer = split is fold
            ids, held = split["train"], split["test"]
            y, actual = [np.asarray([labels[k] for k in keys]) for keys in (ids, held)]
            feature_sets = build_features(means, demog, qc, ids, held, branches)
            for name, (x, x_held) in feature_sets.items():
                choices = [grid[int(np.argmax(scores[name] / len(fold["inner"])))]] if outer else grid
                for index, setting in enumerate(choices):
                    model = Ridge(alpha=setting) if regression else LogisticRegression(
                        C=setting, class_weight="balanced", random_state=PLAN["seed"], max_iter=2000)
                    model.fit(x,y)
                    pred = model.predict(x_held)
                    score = -mean_absolute_error(actual,pred) if regression else balanced_accuracy_score(actual,pred)
                    if not outer:
                        scores[name][index] += score
                        continue
                    row = dict(repeat=fold["repeat"], fold=fold["fold"], test_subjects=held,
                               y_true=actual.tolist(), y_pred=pred.tolist(), setting=setting,
                               inner_scores=(scores[name] / len(fold["inner"])).tolist())
                    if regression:
                        row.update(mae=-score,r2=r2_score(actual,pred),
                                   spearman=spearmanr(actual,pred).statistic)
                    else:
                        classes = model.classes_
                        probability = model.predict_proba(x_held)
                        row.update(ba=score, macro_f1=f1_score(actual,pred,average="macro"),
                                   class_probabilities=probability.tolist(),
                                   recall=dict(zip(map(str,classes),recall_score(actual,pred,labels=classes,average=None))))
                        if len(classes)==2:
                            row["auc"] = roc_auc_score(actual,probability[:,1])
                    result[name].append(row)
    return result


def summarize(rows, regression=False):
    records=[]
    for row in rows:
        record = {key:row[key] for key in (("mae","r2","spearman") if regression else ("ba","macro_f1","auc")) if key in row}
        record.update({f"recall_{key}":value for key,value in row.get("recall",{}).items()})
        records.append(dict(repeat=row["repeat"], **record))
    data = pd.DataFrame(records).groupby("repeat").mean()
    return dict(mean=data.mean().to_dict(), by_repeat=data.reset_index().to_dict("records"), folds=rows)


def paired(results, low, high, subjects):
    a,b = (results[key]["folds"] for key in (low,high))
    for x,y in zip(a,b,strict=True):
        for key in ("repeat","fold","test_subjects","y_true"):
            if x[key]!=y[key]:
                raise ValueError("Paired fold mismatch")
    return dict(delta_ba=results[high]["mean"]["ba"]-results[low]["mean"]["ba"],
                interval=paired_ba_interval(a,b,sorted(subjects),np.random.default_rng(PLAN["seed"]),PLAN["bootstrap_draws"]))


def regression_splits(subjects):
    ids=np.asarray(sorted(subjects))
    plan=[]
    for repeat in range(PLAN["regression_repeats"]):
        outer=KFold(PLAN["regression_outer_folds"],shuffle=True,random_state=PLAN["seed"]+repeat)
        for index,(train,test) in enumerate(outer.split(ids)):
            inner=KFold(PLAN["regression_inner_folds"],shuffle=True,random_state=PLAN["seed"]+100+repeat*5+index)
            plan.append(dict(repeat=repeat,fold=index,train=ids[train].tolist(),test=ids[test].tolist(),
                             inner=[dict(train=ids[train[a]].tolist(),test=ids[train[b]].tolist()) for a,b in inner.split(train)]))
    return plan


def metadata(table, age, sex):
    ages=pd.to_numeric(table[age],errors="coerce")
    sex_code=table[sex].str.upper().map({"F":0,"M":1})
    return {key:np.array([a,s]) for key,a,s in zip(table.index,ages,sex_code) if np.isfinite([a,s]).all()}


def pd_inputs():
    raw, cache=(ROOT / P0["paths"][key] for key in ("raw","cache"))
    labels=split_labels(raw,cache)
    table=pd.read_csv(raw/"participants.tsv",sep="\t").set_index("participant_id")
    epoch=pd.read_parquet(cache/"epoch_meta.parquet")
    means,alt,qc={},{},{}
    cutoff=PLAN["pd_qc_alternative_upper_uv"]
    for key,cov,fixed in iter_subject_covariances(cache,labels,epoch,P0):
        means[key]=subject_means(fixed)
        rows=epoch[epoch.subject==key]
        valid=rows[~rows.rejected]
        amplitudes=rows.max_ptp_uv.to_numpy()
        qc[key]=np.array([rows.rejected.mean(),len(rows),len(valid),np.median(amplitudes),np.quantile(amplitudes,.75)])
        eligible=np.flatnonzero(valid.max_ptp_uv.to_numpy()<=cutoff)
        if len(eligible)>=10:
            alt[key]=subject_means(cov[:,evenly_spaced(eligible,10)])
    return raw,labels,means,alt,qc,table,epoch


def grouped_qc(table, epoch, labels):
    rows=[]
    for group in sorted(table.GROUP.unique()):
        for retained in (True,False):
            people=table[(table.GROUP==group)&(table.index.isin(labels)==retained)]
            n=len(people)
            sub=epoch[epoch.subject.isin(people.index)]
            def col(name):
                values=pd.to_numeric(people[name],errors="coerce").dropna()
                return dict(n=int(len(values)),missing=n-len(values),mean=float(values.mean()) if len(values) else None)
            rows.append(dict(group=group,retained=retained,n=n,age=col("AGE"),moca=col("MOCA"),
                             sex=people.GENDER.fillna("missing").value_counts().to_dict(),
                             candidate_epochs=len(sub),rejected=int(sub.rejected.sum()),
                             rejection_rate=float(sub.rejected.mean()) if len(sub) else None,
                             mean_subject_rejection=float(sub.groupby("subject").rejected.mean().mean()) if len(sub) else None))
    return rows


def classification(task, labels, means, demog, qc, folds, settings):
    selected={k:v for k,v in labels.items() if k in demog}
    folds=clean_folds(folds,selected)
    validate_folds(folds,selected,settings)
    branches={"A":["demo"],"B":["eeg"],"C":["demo","eeg"],
              "A_quadratic":["quadratic"],"C_quadratic":["quadratic","eeg"]}
    if qc:
        branches.update(A_QC=["demo","qc"],C_QC=["demo","qc","eeg"])
    models={k:summarize(v) for k,v in nested(selected,means,demog,qc,folds,branches).items()}
    pairs=[("A","C"),("A","B"),("A_quadratic","C_quadratic")]
    if qc:
        pairs.append(("A_QC","C_QC"))
    print(f"{task}: {len(selected)} subjects, classification complete",flush=True)
    return dict(n=len(selected),counts=pd.Series(selected).value_counts().to_dict(),
                excluded_metadata=sorted(set(labels)-set(selected)),split_manifest=folds,models=models,
                contrasts={f"{high}-{low}":paired(models,low,high,selected) for low,high in pairs})


def regression(target, means, demog):
    observed={k:float(v) for k,v in target.items() if k in means and k in demog and pd.notna(v)}
    if len(observed)<25:
        return {"status":"insufficient labels","n":len(observed)}
    folds=regression_splits(observed)
    models=nested(observed,means,demog,{},folds,{"covariates":["demo"],"covariates_EEG":["demo","eeg"]},regression=True)
    values=pd.Series(observed)
    return dict(n=len(observed),missing_in_eligible=sum(k in demog and k in means for k in target)-len(observed),
                distribution=values.describe().to_dict(),max_30=int((values==30).sum()),splits=folds,
                models={k:summarize(v,True) for k,v in models.items()})


def main(which):
    frozen=read_json(ROOT/"manifests/dispersion_followup_freeze.json")
    assert_snapshot(frozen["sha256"])
    protocol=ROOT/"config/phase3_eeg.yaml"
    info={"protocol_sha256":hashlib.sha256(protocol.read_bytes()).hexdigest(),"seed":PLAN["seed"],
          "versions":{key:importlib.metadata.version(key) for key in ("numpy","scipy","pandas","scikit-learn","pyriemann","mne")}}
    if which=="pd":
        raw, labels, means, alt, qc, table, epoch=pd_inputs()
        manifest=read_json(ROOT/"manifests/pd_ds004584_splits.json")
        folds,settings=manifest["folds"],P0["splits"]
        demog=metadata(table,"AGE","GENDER")
        info["classification"]=classification("PD/HC",labels,means,demog,qc,folds,settings)
        info["selection_qc"]=grouped_qc(table,epoch,labels)
        write_json(OUT/"pd.json",info)
        target=table.loc[table.GROUP=="PD","MOCA"]
        info["MoCA"]=regression(target,means,demog)
        common={k:v for k,v in labels.items() if k in alt}
        restricted=clean_folds(folds,common)
        validate_folds(restricted,common,settings)
        diagnostics={}
        for name, features in (("original_QC_on_common",means),("strict_QC",alt)):
            diagnostics[name]=summarize(nested(common,features,demog,qc,restricted,{"B":["eeg"]})["B"])
        info["alternative_QC"]=dict(n=len(common),counts=pd.Series(common).value_counts().to_dict(),
             excluded=sorted(set(labels)-set(common)),cutoff_uv=PLAN["pd_qc_alternative_upper_uv"],models=diagnostics,split_manifest=restricted,
             contrast=paired(diagnostics,"original_QC_on_common","strict_QC",common))
        subset={k:v for k,v in labels.items() if v==0 or table.at[k,"MOCA"]>=PLAN["pd_preserved_moca_min"]}
        if min(pd.Series(subset).value_counts())>=PLAN["pd_preserved_moca_min_class_count"] and len(set(subset.values()))==2:
            info["PD_MoCA_ge_26"]=classification("PD MoCA ≥26 / HC",subset,means,demog,{},folds,settings)
        else:
            info["PD_MoCA_ge_26"]=dict(status="insufficient class size",counts=pd.Series(subset).value_counts().to_dict())
    else:
        settings=yaml.safe_load((ROOT/"config/phase1_p1_4.yaml").read_text())["preprocessing"]
        labels,means,_,_=ad_features(settings,retain_epochs=True)
        locked=read_json(ROOT/"results/ds004504_b0_b2_dispersion.json")
        table=pd.read_csv(ROOT/settings["raw_root"]/"participants.tsv",sep="\t").set_index("participant_id")
        demog=metadata(table,"Age","Gender")
        for task, classes in (("AD_FTD_HC",(0,1,2)),("AD_FTD",(0,1))):
            name=task.replace("_","/")
            info[task]=classification(name,{k:v for k,v in labels.items() if v in classes},
                means,demog,{},locked[name]["fold_manifest"],locked["nested_cv"])
            write_json(OUT/"ad.json",info)
        target=table.loc[table.Group.isin(["A","F"]),"MMSE"]
        mmse_demo={k:np.append(v,labels[k]) for k,v in demog.items() if labels[k] in (0,1)}
        info["MMSE"]=regression(target,means,mmse_demo)
    assert_snapshot(frozen["sha256"])
    write_json(OUT/f"{which}.json",info)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1])
