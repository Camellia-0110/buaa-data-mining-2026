"""Task 4. No labels are used before scoring is complete."""
from common import *
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

def run():
    with zipfile.ZipFile(DATA/'thyroid.zip') as z:
        a,b = [pd.read_csv(z.open('thyroid/'+s+'-set.csv')) for s in ['train','test']]
    assert list(b.columns)==list(a.columns)+['label'] and not a.isna().any().any()
    fit, cal = split(len(a))
    x = a.values[fit]
    q = np.vstack([a.values[cal],b[a.columns].values])
    scaler = StandardScaler().fit(x)
    m,t = scaler.transform(x),scaler.transform(q)
    r = RobustScaler().fit(x)
    scores = {'Center':np.linalg.norm(t,axis=1),'KNN':knn(t,m),
              'RobustKNN':knn(r.transform(q),r.transform(x))}
    for name,model in [
        ('LOF',LocalOutlierFactor(n_neighbors=20,novelty=True)),
        ('IForest',IsolationForest(n_estimators=300,max_samples=256,random_state=SEED,n_jobs=1)),
        ('OCSVM',OneClassSVM(kernel='rbf',nu=.05,gamma='scale'))]:
        scores[name] = -model.fit(m).score_samples(t)
    for j in range(6):
        scores[f'Drop{j+1}']=knn(np.delete(t,j,axis=1),np.delete(m,j,axis=1))
    y = b.label.to_numpy(int)
    evaluate('thyroid',np.arange(len(b)),y,{k:np.split(v,[len(cal)]) for k,v in scores.items()})
    # Duplicates across supplied partitions can make nearest-neighbor scores optimistic.
    train_rows = set(map(tuple,a.values))
    overlap = np.array([tuple(row) in train_rows for row in b[a.columns].values])
    te = scores['KNN'][len(cal):]
    result = dict(overlap=int(overlap.sum()),positives_in_overlap=int(y[overlap].sum()),
                  duplicates_train=int(a.duplicated().sum()),duplicates_test=int(b[a.columns].duplicated().sum()),
                  fit=len(fit),cal=len(cal),auc_excluding_overlap=roc_auc_score(y[~overlap],te[~overlap]))
    (OUT/'thyroid_audit.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    run()
