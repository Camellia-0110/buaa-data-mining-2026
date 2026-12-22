"""Independent checks: recompute metrics from scores and original labels."""
import hashlib
from common import *
from sklearn.metrics import adjusted_rand_score
from numpy.testing import assert_allclose

def check():
    sizes={'hazelnut':(55,15,40),'zipper':(47,15,40),'thyroid':(1933,94,368)}
    for domain,(n,npos,ncal) in sizes.items():
        s=pd.read_csv(OUT/f'{domain}_scores.csv')
        m=pd.read_csv(OUT/f'{domain}_metrics.csv').set_index('method')
        cal=pd.read_csv(OUT/f'{domain}_calibration.csv')
        assert len(s)==n and s.id.is_unique and s.label.sum()==npos and len(cal)==ncal
        if domain=='thyroid':
            with zipfile.ZipFile(DATA/'thyroid.zip') as z:
                lab=pd.read_csv(z.open('thyroid/test-set.csv')).label
        else:
            with zipfile.ZipFile(DATA/'Image_Anomaly_Detection.zip') as z:
                lab=json.loads(z.read('Image_Anomaly_Detection/image_anomaly_labels.json'))
                lab=[int(lab[i]['label']=='bad') for i in s.id]
            heat=np.load(OUT/(domain+'_patches.npz'))['maps'].reshape(n,1024)
            assert_allclose(s.KNN,np.sort(heat,axis=1)[:,-10:].mean(1),rtol=1e-5)
        assert_allclose(s.label,lab)
        for name in m.index:
            tau=threshold(cal[name])
            for k,v in measure(s.label,s[name],tau).items():
                assert_allclose(m.loc[name,k],v,rtol=1e-6,atol=1e-8)
        flags=pd.read_csv(OUT/f'{domain}_decisions.csv')
        assert np.array_equal(flags.flag,s.KNN>threshold(cal.KNN))
        if domain!='thyroid':
            tr=pd.read_csv(OUT/f'{domain}_threshold_train.csv')
            assert len(tr)==90 and tr.label.sum()==50 and tr.id.is_unique
            assert tr.id.str.contains('/train/').all()
            x=np.unique(tr.distance)
            cuts=(x[1:]+x[:-1])/2
            a=tr.loc[tr.label==0,'distance'].to_numpy()
            b=tr.loc[tr.label==1,'distance'].to_numpy()
            # Independent balanced-accuracy criterion; break ties by a larger threshold.
            _,tau=max((int((a<=c).sum())*5+int((b>c).sum())*4,c) for c in cuts)
            tb=pd.read_csv(OUT/f'{domain}_threshold_test.csv').set_index('rule')
            for k,v in measure(s.label,s.KNN,tau).items():
                assert_allclose(tb.loc['train_balanced',k],v,rtol=1e-6,atol=1e-7)
        grid=pd.read_csv(OUT/f'{domain}_neighbor_scores.csv')
        assert grid.split.tolist()==['calibration']*ncal+['test']*n
        assert_allclose(grid.k5,np.r_[cal.KNN,s.KNN],rtol=2e-6,atol=1e-6)
        sweep=pd.read_csv(OUT/'cross_neighbors.csv')
        ks=sweep[sweep.domain==domain].set_index('k')
        assert list(ks.index)==[1,3,5,10]
        for k in ks.index:
            x=grid[f'k{k}'].values
            for col,v in measure(s.label,x[ncal:],threshold(x[:ncal])).items():
                assert_allclose(ks.loc[k,col],v,rtol=2e-6,atol=1e-6)
        assert_allclose(ks.loc[5,['tp','fp','tn','fn']].values.astype(float),
                        m.loc['KNN',['tp','fp','tn','fn']].values.astype(float))
    stress=pd.read_csv(OUT/'cluster_repeated.csv')
    assert len(stress)==100 and len(stress.drop_duplicates(['feature','seed','perturb_seed']))==100
    splits=pd.read_csv(OUT/'thyroid_splits.csv')
    assert len(splits)==30 and (splits.tp+splits.fn==94).all() and (splits.tn+splits.fp==1839).all()
    forward=pd.read_csv(OUT/'weather_forward.csv')
    assert list(forward.month)==[3,4,5] and all(np.diff(forward.fit)==forward.val.values[:2])
    assert_allclose(forward.iloc[-1].boost,pd.read_csv(OUT/'weather_metrics.csv').set_index('method').loc['Boost','val_rmse'])
    w=pd.read_csv(OUT/'weather_predictions.csv',parse_dates=['date'])
    r=pd.read_csv(DATA/'weather.csv',parse_dates=['date']).drop_duplicates('date').set_index('date')
    assert len(w)==8752 and w.date.is_monotonic_increasing and w.date.is_unique
    for k in range(13):
        h=r['CO2 (ppm)'].reindex(w.date-pd.Timedelta(minutes=10*k)).values
        assert np.all(np.isfinite(h)&(h!=-9999))
        if k<2: assert_allclose(w['observed' if k==0 else 'Persistence'],h)
    test=w[w.split=='test']
    for row in pd.read_csv(OUT/'weather_metrics.csv').itertuples():
        err=test[row.method]-test.observed
        assert_allclose([row.rmse,row.mae],[np.mean(err**2)**.5,np.abs(err).mean()])
    c=pd.read_csv(OUT/'cluster_predictions.csv')
    assert len(c)==600 and c.image.is_unique
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        labels=json.loads(z.read('Cluster/cluster_labels.json'))
        assert [labels[i.split('/')[-1]] for i in c.image]==list(c.label)
    for row in pd.read_csv(OUT/'cluster_metrics.csv').itertuples():
        p=c[f'{row.feature}_{row.model}_{row.seed}']
        assert_allclose([row.acc,row.ari],[(p==c.label).mean(),adjusted_rand_score(c.label,p)])
    for name in ['patches','cluster','thyroid','weather','cross']:
        assert (FIG/(name+'.pdf')).read_bytes().startswith(b'%PDF-')
    digests={}
    for name in ['Cluster.zip','Image_Anomaly_Detection.zip','weather.csv','thyroid.zip','course-report-template.zip']:
        with (DATA/name).open('rb') as f:
            digests[name]=hashlib.file_digest(f,'sha256').hexdigest()
    (OUT/'inputs.json').write_text(json.dumps(digests,indent=2)+'\n')
    print('PASS: labels, windows, calibration, heat maps, cluster scores, forecasts and figures.')
if __name__=='__main__':
    check()
