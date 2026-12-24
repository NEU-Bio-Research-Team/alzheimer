"""Exploratory PD PSD decomposition and fixed-band comparisons."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from scipy.signal import find_peaks
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from scripts.run_phase0_p0 import split_labels, write_json
from scripts.run_phase3_eeg import P0, OUT, nested, summarize, paired
from scripts.run_phase2_pd_b2 import assert_snapshot
from scripts.run_dispersion_followup import read_json


def spectral(freq, psd):
    if np.any(psd<=0) or not np.isfinite(psd).all():
        raise ValueError("PSD must be positive and finite")
    pooled=psd.mean(axis=0)
    fit=(freq>=2)&(freq<=40)
    x=np.log10(freq[fit])[:,None]
    y=np.log10(pooled[fit])
    model=HuberRegressor(max_iter=500,alpha=0).fit(x,y)
    predicted=model.predict(x)
    residual=y-predicted
    fit_freq=freq[fit]
    power=np.array([np.log10(np.trapezoid(pooled[(freq>=lo)&(freq<=hi)],freq[(freq>=lo)&(freq<=hi)]))
                    for lo,hi in P0["bands"].values()])
    extra=[float(model.intercept_),float(-model.coef_[0])]
    for lo,hi in [(8,13),(13,30)]:
        mask=(fit_freq>=lo)&(fit_freq<=hi)
        band=residual[mask]
        indices,props=find_peaks(band,prominence=.10,height=0)
        if len(indices):
            top=indices[np.argmax(props["prominences"])]
            extra.extend([1,float(fit_freq[mask][top]-(lo+hi)/2),float(band[top])])
        else:
            extra.extend([0,0,0])
    return power,np.asarray(extra),float(r2_score(y,predicted))


def main():
    raw,cache=(ROOT/P0["paths"][key] for key in ("raw","cache"))
    labels=split_labels(raw,cache)
    folds=read_json(ROOT/"manifests/pd_ds004584_splits.json")["folds"]
    power, combined, quality={}, {}, {}
    for key in labels:
        with np.load(cache/f"{key}_psd.npz") as dataset:
            base,extra,fit=spectral(dataset["hz"],dataset["psd"])
        power[key]=base
        combined[key]=np.r_[base,extra]
        quality[key]={"r2":fit,"alpha_peak":bool(extra[2]),"beta_peak":bool(extra[5]),
                      "exponent":float(extra[1])}
    summaries={}
    for name,mapping in (("fixed_power",power),("fixed_power_plus_periodic_aperiodic",combined)):
        summaries[name]=summarize(nested(labels,{},mapping,{},folds,{name:["demo"]})[name])
    write_json(OUT/"pd_psd.json",dict(quality=quality,summaries=summaries,split_manifest=folds,
                     contrast=paired(summaries,"fixed_power","fixed_power_plus_periodic_aperiodic",labels)))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
