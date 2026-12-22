"""Shared evaluation and frozen split rules. Run from any directory."""
import os, io, json, zipfile, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score,
    confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DM_DATA", ROOT.parent / "DM_2026_Dataset"))
OUT = ROOT / "results"
CACHE = ROOT / ".cache"
FIG = OUT / "figures"
for d in (OUT, CACHE, FIG):
    d.mkdir(exist_ok=True, parents=True)
SEED = 2026
K = 5
ALPHA = 0.05

def split(n):
    # One untouched normal calibration set; no abnormal examples for thresholding.
    return train_test_split(np.arange(n), test_size=.2, random_state=SEED)

def knn(q, memory, k=K, return_distances=False):
    """Euclidean distances to k nearest rows, in bounded-memory blocks."""
    q, memory = (np.ascontiguousarray(x, dtype='float32') for x in (q, memory))
    m2 = (memory**2).sum(1)
    scores = []
    for i in range(0, len(q), 384):
        a = q[i:i+384]
        d = a @ memory.T
        d *= -2
        d += m2
        d += (a**2).sum(1)[:,None]
        d.partition(k-1, axis=1)
        vals = np.sqrt(np.maximum(0, d[:,:k]))
        scores.append(np.sort(vals, axis=1) if return_distances else vals.mean(1))
    return np.concatenate(scores)

def threshold(cal, alpha=ALPHA):
    j = math.ceil((len(cal)+1)*(1-alpha))
    return np.sort(cal)[j-1] if j <= len(cal) else np.inf

def measure(y, score, tau):
    pred = score > tau
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auc=roc_auc_score(y,score), ap=average_precision_score(y,score),
                threshold=tau, tp=tp,fp=fp,tn=tn,fn=fn,recall=tp/(tp+fn),fpr=fp/(fp+tn),
                precision=tp/max(1,tp+fp),f1=f1_score(y,pred,zero_division=0))

def evaluate(domain, ids, y, methods):
    """Methods map names to pairs of calibration and test scores."""
    rows, df = [], pd.DataFrame({'id':ids,'label':y})
    for name,(cal,s) in methods.items():
        tau = threshold(cal)
        rows.append(dict(domain=domain,method=name,**measure(y,s,tau)))
        df[name] = s
    pd.DataFrame(rows).to_csv(OUT/f'{domain}_metrics.csv',index=False)
    df.to_csv(OUT/f'{domain}_scores.csv',index=False)
    pd.DataFrame({k:v[0] for k,v in methods.items()}).to_csv(OUT/f'{domain}_calibration.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)

def image(z,name,size=256):
    with Image.open(io.BytesIO(z.read(name))) as im:
        return np.asarray(im.convert("RGB").resize((size,size),Image.Resampling.LANCZOS))
