"""Additional, descriptive stress test (no model selection)."""
from cluster import *

def run(perturb_seed):
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        ids=sorted(n for n in z.namelist() if n.startswith('Cluster/dataset/') and n.endswith('.png'))
        ims=np.stack([image(z,n) for n in ids])
    rng=np.random.default_rng(perturb_seed)
    # Independently rotate each sample by a multiple of 90 degrees and vary exposure.
    turns=rng.integers(0,4,size=len(ids))
    gamma=np.exp(rng.uniform(-np.log(2),np.log(2),size=len(ids)))
    photos=np.stack([np.round(255*(np.rot90(x,k)/255.)**g).astype('uint8')
                     for x,k,g in zip(ims,turns,gamma)])
    cols=embedding(np.sqrt(np.array([np.hstack([np.histogram(x[:,:,i],bins=32,range=(0,256))[0]
                        for i in range(3)]) for x in photos])))
    hogs=embedding(np.stack([hog(x.mean(2),orientations=9,pixels_per_cell=(32,32),
                       cells_per_block=(2,2)) for x in photos]))
    enc=train_filters(photos,np.arange(len(ids)))
    deep=embedding(np.stack([global_summary(features(x,enc)) for x in photos]))
    fused=normalize(np.hstack((hogs,cols,deep)))
    rows=[]
    for name,x in [('HOG',hogs),('Color',cols),('PCAConv',deep),('Fusion',fused)]:
        for seed in range(2026,2031):
            k=KMeans(6,n_init=20,random_state=seed).fit_predict(x)
            rows.append((name,seed,k))
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        lab=json.loads(z.read('Cluster/cluster_labels.json'))
    y=np.unique([lab[n.split('/')[-1]] for n in ids],return_inverse=True)[1]
    res=[]
    for name,seed,k in rows:
        mat=confusion_matrix(y,k)
        a,b=linear_sum_assignment(-mat)
        res.append(dict(feature=name,seed=seed,acc=mat[a,b].sum()/len(y),
                        ari=adjusted_rand_score(y,k),nmi=normalized_mutual_info_score(y,k)))
    df=pd.DataFrame(res)
    print(df.groupby('feature').mean())
    df['perturb_seed']=perturb_seed
    return df

if __name__=='__main__':
    parts=[run(seed) for seed in range(SEED,SEED+5)]
    parts[0].drop(columns='perturb_seed').to_csv(OUT/'cluster_stress.csv',index=False)
    full=pd.concat(parts,ignore_index=True)
    full.to_csv(OUT/'cluster_repeated.csv',index=False)
    print(full.groupby(['feature','perturb_seed']).acc.mean().groupby(level=0).agg(['mean','std']))
