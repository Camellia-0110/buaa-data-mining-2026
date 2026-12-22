"""Additional checks on time-ordered validation and calibration uncertainty.
No choice of split/algorithm is made on the basis of these outputs.
"""
from common import *
from weather import load_windows, details
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

def forward():
    times,w,y,_=load_windows()
    last=w[:,-1,-1]
    rows=[]
    for start in pd.date_range('2020-03-01','2020-05-01',freq='MS'):
        a=times<start
        b=(times>=start)&(times<start+pd.offsets.MonthBegin())
        assert times[b].max()<pd.Timestamp('2020-06-01')
        z=StandardScaler().fit(w[a].reshape(-1,21))
        tr=z.transform(w[a].reshape(-1,21)).reshape(-1,252)
        val=z.transform(w[b].reshape(-1,21)).reshape(-1,252)
        tree=HistGradientBoostingRegressor(learning_rate=.06,max_iter=100,max_leaf_nodes=15,
            l2_regularization=10,min_samples_leaf=35,early_stopping=False,random_state=SEED)
        p=last[b]+tree.fit(tr,y[a]-last[a]).predict(val)
        rows.append(dict(month=start.month,fit=a.sum(),val=b.sum(),
            persistence=details(y[b],last[b])['rmse'],boost=details(y[b],p)['rmse']))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'weather_forward.csv',index=False)
    print(t)

def calibration():
    with zipfile.ZipFile(DATA/'thyroid.zip') as z:
        a,b=[pd.read_csv(z.open('thyroid/'+s+'-set.csv')) for s in ['train','test']]
    rows=[]
    for seed in range(SEED,SEED+30):
        fit,cal=train_test_split(np.arange(len(a)),test_size=.2,random_state=seed)
        ref=a.values[fit]
        z=StandardScaler().fit(ref)
        q=z.transform(np.vstack([a.values[cal],b[a.columns].values]))
        val,score=np.split(knn(q,z.transform(ref)),[len(cal)])
        rows.append(dict(seed=seed,**measure(b.label.values,score,threshold(val))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'thyroid_splits.csv',index=False)
    print(df.agg(['mean','std','min','max']).T)

if __name__=='__main__':
    forward()
    calibration()
