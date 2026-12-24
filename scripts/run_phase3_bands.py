"""Exploratory nested alpha/beta omission tests on the original folds."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from threadpoolctl import threadpool_limits
from scripts.run_dispersion_followup import read_json,ad_features
from scripts.run_phase0_p0 import write_json
from scripts.run_phase3_eeg import OUT,pd_inputs,nested,summarize,paired


def main(dataset):
    completed=read_json(OUT/f"{dataset}.json")
    if dataset=="pd":
        _,labels,means,*_=pd_inputs()
        tasks={"classification":labels}
    else:
        prep=yaml.safe_load((ROOT/"config/phase1_p1_4.yaml").read_text())["preprocessing"]
        labels,means,_,_=ad_features(prep,retain_epochs=True)
        tasks={"AD_FTD_HC":labels,"AD_FTD":{k:v for k,v in labels.items() if v in (0,1)}}
    result={}
    for task,task_labels in tasks.items():
        source=completed[task]
        folds=source["split_manifest"]
        subset={key:value for key,value in task_labels.items() if key not in source["excluded_metadata"]}
        models={"B":source["models"]["B"]}
        for name,keep in (("without_alpha",[0,1,3]),("without_beta",[0,1,2])):
            trimmed={key:matrix[keep] for key,matrix in means.items()}
            models[name]=summarize(nested(subset,trimmed,{}, {},folds,{name:["eeg"]})[name])
        result[task]=dict(models=models,splits=folds,contrasts={name:paired(models,"B",name,subset)
                             for name in ("without_alpha","without_beta")})
        print(f"{task}: done",flush=True)
        write_json(OUT/f"{dataset}_bands.json",result)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1])
