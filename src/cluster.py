"""Unsupervised clustering, with a separate post-hoc evaluator."""
from vision import *
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score,normalized_mutual_info_score,
                             silhouette_score,confusion_matrix)
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

def embedding(x):
    scores=PCA(n_components=32,svd_solver='full').fit_transform(x)
    return normalize(scores)

def run():
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        ids=sorted(n for n in z.namelist() if n.startswith('Cluster/dataset/') and n.endswith('.png'))
        imgs=np.stack([image(z,n) for n in ids])
    assert len(ids)==600
    gray=imgs.mean(axis=3)
    # Equal sizes before feature extraction; never use source filename or dimensions.
    brightness=gray.mean((1,2))[:,None]
    hogs=np.stack([hog(x,orientations=9,pixels_per_cell=(32,32),cells_per_block=(2,2)) for x in gray])
    colors=np.array([np.hstack([np.histogram(x[:,:,i],bins=32,range=(0,256))[0] for i in range(3)]) for x in imgs])
    enc=train_filters(imgs,np.arange(len(ids)))
    deep=np.stack([global_summary(features(x,enc)) for x in imgs])
    H,C,D=embedding(hogs),embedding(np.sqrt(colors)),embedding(deep)
    fused=normalize(np.hstack((H,C,D)))
    featuresets={'Brightness':brightness,'HOG':H,'Color':C,'PCAConv':D,'Fusion':fused}
    assignments={}
    for name,x in featuresets.items():
        for seed in (2026,2027,2028,2029,2030):
            assignments[name,'KMeans',seed]=KMeans(6,n_init=20,random_state=seed).fit_predict(x)
    # Set K=6 as supplied, use identical fusion input for all three algorithms.
    for seed in (2026,2027,2028,2029,2030):
        assignments['Fusion','GMM',seed]=GaussianMixture(6,covariance_type='diag',n_init=5,
                                                       reg_covar=1e-5,random_state=seed).fit_predict(fused)
        assignments['Fusion','Spectral',seed]=SpectralClustering(6,affinity='rbf',gamma=4,
                                           n_init=20,random_state=seed).fit_predict(fused)
    xy=PCA(2,svd_solver='full').fit_transform(fused)
    # Labels are opened only when every clustering has been fixed.
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        labels=json.loads(z.read('Cluster/cluster_labels.json'))
    names,y=np.unique([labels[n.split('/')[-1]] for n in ids],return_inverse=True)
    points=pd.DataFrame({'image':ids,'label':names[y],'PC1':xy[:,0],'PC2':xy[:,1]})
    metrics=[]
    for (name,model,seed),pred in assignments.items():
        mat=confusion_matrix(y,pred,labels=range(6))
        i,j=linear_sum_assignment(-mat)
        aligned=np.argsort(j)[pred]
        points[f'{name}_{model}_{seed}']=names[aligned]
        metrics.append(dict(feature=name,model=model,seed=seed,acc=(aligned==y).mean(),
            ari=adjusted_rand_score(y,pred),nmi=normalized_mutual_info_score(y,pred),
            sil=silhouette_score(featuresets[name],pred)))
    points.to_csv(OUT/'cluster_predictions.csv',index=False)
    df=pd.DataFrame(metrics)
    df.to_csv(OUT/'cluster_metrics.csv',index=False)
    print(df.groupby(['feature','model']).agg({k:['mean','std'] for k in ['acc','ari','nmi','sil']}).round(4).to_string())

if __name__=='__main__':
    run()
