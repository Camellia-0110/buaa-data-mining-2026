"""One detector for sets of image patches or singleton tabular rows.

The main results use five neighbors. This separate experiment reconstructs
both normal reference sets and varies k while holding the partitions fixed.
"""
from common import *
from vision import load_domain, train_filters, features
from sklearn.preprocessing import StandardScaler

def score_units(units, memory, neighbors=(1,3,5,10)):
    """units has shape (objects, units per object, feature dimension)."""
    n,u,d=units.shape
    assert memory.shape[1]==d and 1<=min(neighbors)<=max(neighbors)<=len(memory)
    L=max(1,int(.01*u+.5))
    distances=knn(units.reshape(-1,d),memory,max(neighbors),return_distances=True)
    distances=distances.reshape(n,u,-1)
    for k in neighbors:
        local=distances[:,:,:k].mean(axis=-1)
        yield k,np.partition(local,-L,axis=1)[:,-L:].mean(axis=1)

def prepare(name):
    if name=='thyroid':
        with zipfile.ZipFile(DATA/'thyroid.zip') as z:
            a,b=[pd.read_csv(z.open('thyroid/'+s+'-set.csv')) for s in ['train','test']]
        fit,cal=split(len(a))
        train=a.values[fit]
        query=np.vstack([a.values[cal],b[a.columns].values])[:,None,:]
    else:
        names,images=load_domain(name)
        fit,cal=split(200)
        test=np.arange(250,len(images))
        enc=train_filters(images,fit)
        train=np.concatenate([features(images[i],enc) for i in fit],axis=0)
        query=np.stack([features(images[i],enc) for i in np.r_[cal,test]])
    z=StandardScaler().fit(train)
    if name!='thyroid':
        train=train[np.random.default_rng(SEED).choice(len(train),16384,replace=False)]
    units=z.transform(query.reshape(-1,query.shape[-1])).reshape(query.shape)
    return units,z.transform(train),len(cal)

def run():
    summary=[]
    for name in ['hazelnut','zipper','thyroid']:
        units,memory,ncal=prepare(name)
        raw={}
        for k,s in score_units(units,memory):
            raw['k'+str(k)]=s
        # Only access the saved evaluation labels after all scores are fixed.
        ref=pd.read_csv(OUT/f'{name}_scores.csv')
        normal=pd.read_csv(OUT/f'{name}_calibration.csv')
        np.testing.assert_allclose(raw['k5'],np.r_[normal.KNN,ref.KNN],rtol=2e-6,atol=1e-6)
        for method,s in raw.items():
            stats=measure(ref.label,s[ncal:],threshold(s[:ncal]))
            summary.append(dict(domain=name,k=int(method[1:]),**stats))
        raw=pd.DataFrame(raw)
        raw.insert(0,'split',['calibration']*ncal+['test']*len(ref))
        raw.to_csv(OUT/f'{name}_neighbor_scores.csv',index=False)
    table=pd.DataFrame(summary)
    table.to_csv(OUT/'cross_neighbors.csv',index=False)
    print(table.round(5).to_string(index=False))

if __name__=='__main__':
    run()
