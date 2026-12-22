"""Matched stratified bootstrap and non-parametric calibration on three domains."""
from common import *
from scipy.stats import rankdata

DOMAINS=['hazelnut','zipper','thyroid']

def compare():
    intervals=[]
    points=[]
    transfer=[]
    for domain in DOMAINS:
        d=pd.read_csv(OUT/f'{domain}_scores.csv')
        cal=pd.read_csv(OUT/f'{domain}_calibration.csv')
        y=d.label.to_numpy()
        s=d.KNN.to_numpy()
        rng=np.random.default_rng(SEED)
        pos,neg=[np.flatnonzero(y==v) for v in [1,0]]
        a,b=len(pos),len(neg)
        ix=np.column_stack([rng.choice(pos,(2000,a)),rng.choice(neg,(2000,b))])
        def auc(x):
            r=rankdata(np.asarray(x)[ix],axis=1)
            return (r[:,:a].sum(1)-a*(a+1)/2)/(a*b)
        main=auc(s)
        delta=main-auc(d.Center)
        for method,v in [('KNN',main),('KNN-Center',delta)]:
            lo,hi=np.quantile(v,[.025,.975])
            intervals.append(dict(domain=domain,contrast=method,lo=lo,hi=hi))
        # Direct tail probability, conservative for ties. The quantile rule must agree.
        p=(1+(cal.KNN.values[:,None]>=s).sum(0))/(len(cal)+1)
        for risk in [.025,.05,.10,.15]:
            tau=threshold(cal.KNN,risk)
            assert np.array_equal(p<=risk,s>tau)
            points.append(dict(domain=domain,alpha=risk,**measure(y,s,tau)))
        pd.DataFrame(dict(id=d.id,score=s,p_normal=p,flag=p<=ALPHA)).to_csv(OUT/f'{domain}_decisions.csv',index=False)
        for src in DOMAINS:
            tau=threshold(pd.read_csv(OUT/f'{src}_calibration.csv').KNN)
            transfer.append(dict(source=src,target=domain,**measure(y,s,tau)))
    for fn,rows in [('intervals',intervals),('sensitivity',points),('transfer',transfer)]:
        df=pd.DataFrame(rows)
        df.to_csv(OUT/f'cross_{fn}.csv',index=False)
        print(df.round(4).to_string(index=False))

if __name__=='__main__':
    compare()
