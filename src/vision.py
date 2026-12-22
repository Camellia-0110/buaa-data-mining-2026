"""Two-stage PCA convolutions and position-independent patch matching.
This is a lightweight variant, not an implementation of the full PCANet or PatchCore.
"""
from common import *
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from scipy.ndimage import uniform_filter
from numpy.lib.stride_tricks import sliding_window_view
from skimage.feature import hog

def pool(x,k):
    h,w,d=x.shape
    return x.reshape(h//k,k,w//k,k,d).mean((1,3))

def unfold(x,k,stride):
    p=k//2
    padded=np.pad(x,((p,p),(p,p),(0,0)),mode='reflect')
    a=sliding_window_view(padded,(k,k),axis=(0,1))[::stride,::stride]
    return a.reshape(*a.shape[:2],-1)

def first(im):
    a=unfold((im.astype('f')@np.array([.299,.587,.114],'f')/255.)[...,None],5,2)
    return a-a.mean(2,keepdims=True)

def conv(x,model):
    return ((x-model.mean_) @ model.components_.T).astype('f')

def second(a):
    return unfold(pool(np.concatenate([a.clip(min=0),(-a).clip(min=0)],2),2),3,1)

def train_filters(images,idx):
    rng=np.random.default_rng(SEED)
    def sample(x):
        a=x.reshape(-1,x.shape[-1])
        return a[rng.choice(len(a),160,replace=False)]
    def learn(rows,k):
        return PCA(k,svd_solver='full').fit(np.concatenate(rows))
    chosen=rng.choice(idx,min(len(idx),96),replace=False)
    l1=learn([sample(first(images[i])) for i in chosen],8)
    l2=learn([sample(second(conv(first(images[i]),l1))) for i in chosen],16)
    return l1,l2

def features(im,filters):
    a=conv(first(im),filters[0])
    b=conv(second(a),filters[1])
    rgb=im.astype('f')/255.
    color=pool(rgb,8)
    spread=np.sqrt(np.maximum(0,pool(rgb**2,8)-color**2))
    # 32 by 32 patches. Absolute responses retain contrast, positive/negative
    # channel splitting before conv2 preserves the sign of stage-one edges.
    local=np.concatenate([color,spread,pool(abs(a),4),pool(abs(b),2)],2)
    context=uniform_filter(local,size=(3,3,1),mode='reflect')
    return np.concatenate([local,context],2).reshape(1024,-1)

def global_summary(f):
    return np.hstack([f.mean(0),f.std(0),np.percentile(f,[1,99],axis=0).ravel(),
                      pool(f.reshape(32,32,-1),8).ravel()])

def load_domain(domain):
    with zipfile.ZipFile(DATA/'Image_Anomaly_Detection.zip') as z:
        prefix='Image_Anomaly_Detection/'+domain+'/'
        names=[sorted(n for n in z.namelist() if n.startswith(prefix+part+'/')
                      and n.endswith('.png')) for part in ['train/good','train/bad','test']]
        assert list(map(len,names[:2]))==[200,50]
        names=sum(names,[])
        ims=np.stack([image(z,n) for n in names])
    return names,ims

def top(a,n=10):
    return np.partition(a,-n,axis=1)[:,-n:].mean(1)

def run(domain):
    names,ims=load_domain(domain)
    fit,cal=split(200)
    defects=np.arange(200,250)
    test=np.arange(250,len(names))
    query=np.r_[cal,test]
    enc=train_filters(ims,fit)
    f=np.stack([features(im,enc) for im in ims])
    print(domain,'patches',f.shape,flush=True)
    # Same scaler for all normal-memory and query patches; deterministic subsample.
    rng=np.random.default_rng(SEED)
    bank=f[fit].reshape(-1,f.shape[-1])
    z=StandardScaler().fit(bank)
    m=z.transform(bank[rng.choice(len(bank),16384,replace=False)])
    q=z.transform(f[query].reshape(-1,f.shape[-1]))
    dist=knn(q,m).reshape(len(query),-1)
    center=np.linalg.norm(q,axis=1).reshape(len(query),-1)
    shallow=knn(q[:,:14],m[:,:14]).reshape(len(query),-1)
    scores={'Center':top(center),'Shallow':top(shallow),
            'Mean':dist.mean(1),'Max':dist.max(1),'KNN':top(dist)}
    # Supervised control uses 160 normal and 50 labeled defects. Add their
    # global summaries to a radial kernel classifier; keep calibration disjoint.
    g=np.stack([global_summary(t) for t in f])
    g=StandardScaler().fit(g[fit]).transform(g)
    scores['Global']=knn(g[query],g[fit])
    train=np.r_[fit,np.arange(200,250)]
    svm=SVC(C=5,class_weight='balanced')
    svm.fit(g[train],train>=200)
    scores['SVM']=svm.decision_function(g[query])
    # A fixed combination; use calibration-set location & scale only.
    def standard(v):
        c=v[:len(cal)]
        return (v-c.mean())/max(c.std(),1e-8)
    scores['Hybrid']=standard(scores['KNN'])+.5*standard(scores['SVM'])
    np.savez_compressed(OUT/(domain+'_patches.npz'),maps=dist[len(cal):].reshape(-1,32,32))
    # Supplement: identical representation, different training-only threshold.
    # Defective training images were never part of the normal feature bank.
    defect_d=knn(z.transform(f[defects].reshape(-1,f.shape[-1])),m).reshape(len(defects),-1)
    neg=scores['KNN'][:len(cal)]
    pos=top(defect_d)
    tuning=pd.DataFrame({'id':[names[i] for i in np.r_[cal,defects]],
                         'label':np.r_[np.zeros(len(neg),int),np.ones(len(pos),int)],
                         'distance':np.r_[neg,pos].astype(float)})
    tuning.to_csv(OUT/f'{domain}_threshold_train.csv',index=False)
    unique=np.unique(tuning.distance)
    candidates=(unique[:-1]+unique[1:])/2
    # Exact integer utility for 40 negatives and 50 positives. Favor higher cutoffs at ties.
    utility=[int((neg<=t).sum())*len(pos)+int((pos>t).sum())*len(neg) for t in candidates]
    best=candidates[np.flatnonzero(utility==np.max(utility))[-1]]
    ids=[names[i].split('/',1)[1] for i in test]
    with zipfile.ZipFile(DATA/'Image_Anomaly_Detection.zip') as z:
        lab=json.loads(z.read('Image_Anomaly_Detection/image_anomaly_labels.json'))
    y=np.array([int(lab[n]['label']=='bad') for n in ids])
    score=scores['KNN'][len(cal):]
    records=[]
    for rule,cut in [('normal_only',threshold(neg)),('train_balanced',best)]:
        stats=measure(y,score,cut)
        stats.update(rule=rule,balanced_accuracy=(stats['recall']+1-stats['fpr'])/2)
        records.append(stats)
    pd.DataFrame(records).to_csv(OUT/f'{domain}_threshold_test.csv',index=False)
    print(domain,records,flush=True)
    evaluate(domain,ids,y,{k:np.split(v,[len(cal)]) for k,v in scores.items()})

if __name__=='__main__':
    for name in ['hazelnut','zipper']:
        run(name)
