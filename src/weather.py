"""Causal 12-by-21 input windows, next-step CO2 in ppm. Fixed calendar splits."""
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from copy import deepcopy

def load_windows():
    df=pd.read_csv(DATA/'weather.csv',parse_dates=['date']).set_index('date').sort_index()
    assert df.loc[df.index.duplicated()].equals(df[df.index.isin(df.index[df.index.duplicated()])].head(1))
    data=df[~df.index.duplicated()].asfreq('10min')
    missing=data.isna().all(axis=1)
    sentinels=(data==-9999).sum()
    data=data.replace(-9999,np.nan)
    # No filling of the CO2 target/history. Other channels: carry past observations,
    # for at most three steps. Invalid 13-point sequences are removed as a whole.
    data.iloc[:,:-1]=data.iloc[:,:-1].ffill(limit=3)
    times=data.index[12:]
    raw=np.lib.stride_tricks.sliding_window_view(data.values,13,axis=0).transpose(0,2,1)
    valid=np.isfinite(raw[:,:12]).all((1,2)) & np.isfinite(raw[:,12,-1])
    times=times[valid]
    win=raw[valid,:12,:]
    y=raw[valid,12,-1]
    stop=pd.Timestamp('2020-05-01')
    final=pd.Timestamp('2020-06-01')
    groups=[times<stop,(times>=stop)&(times<final),times>=final]
    assert len(win)==sum(g.sum() for g in groups)
    assert win.shape[1:]==(12,21)
    summary=dict(raw=len(df),unique=df.index.nunique(),grid=len(data),gap=int(missing.sum()),
        sentinel={c:int(t) for c,t in sentinels.items() if t},invalid=int((~valid).sum()),
        samples=[int(x.sum()) for x in groups],periods=[[str(times[g][0]),str(times[g][-1])] for g in groups])
    (OUT/'weather_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(summary,flush=True)
    return times,win,y,groups

def details(y,p):
    return dict(mae=mean_absolute_error(y,p),rmse=np.sqrt(mean_squared_error(y,p)),
                r2=r2_score(y,p),p95=np.quantile(abs(y-p),.95))

def run():
    times,w,y,(a,b,c)=load_windows()
    last=w[:,-1,-1]
    target=y-last
    z=StandardScaler().fit(w[a].reshape(-1,21))
    x=z.transform(w.reshape(-1,21)).reshape(len(w),12,21)
    flat=x.reshape(len(x),-1)
    estimates={'Persistence':last}
    for name,X in [('AR12',x[:,:,-1]),('Ridge',flat),('LastStep',x[:,-1,:]),('NoCO2',x[:,:,:-1].reshape(len(x),-1))]:
        absolute=name=='NoCO2'
        model=Ridge(alpha=100.).fit(X[a],y[a] if absolute else target[a])
        estimates[name]=model.predict(X)+(0 if absolute else last)
    for name,X in [('BoostCO2',x[:,:,-1]),('Boost',flat)]:
        model=HistGradientBoostingRegressor(learning_rate=.06,max_iter=100,max_leaf_nodes=15,
            l2_regularization=10,min_samples_leaf=35,early_stopping=False,random_state=SEED)
        estimates[name]=last+model.fit(X[a],target[a]).predict(X)
    # Chronological validation for early stopping, no internal random validation split.
    hist=[]
    for name,X in [('MLP_CO2',x[:,:,-1]),('MLP',flat)]:
        model=MLPRegressor(hidden_layer_sizes=(64,32),batch_size=256,learning_rate_init=.001,
                           alpha=.01,random_state=SEED,shuffle=True)
        best=float('inf')
        for epoch in range(1,41):
            model.partial_fit(X[a],target[a])
            val=mean_squared_error(target[b],model.predict(X[b]))**.5
            hist.append(dict(method=name,epoch=epoch,validation_rmse=val))
            if val<best:
                best,checkpoint,step=val,deepcopy(model),epoch
            if epoch-step>=8: break
        print(name,'best epoch',step)
        estimates[name]=last+checkpoint.predict(X)
    pd.DataFrame(hist).to_csv(OUT/'learning_curve.csv',index=False)
    df=pd.DataFrame({'date':times,'observed':y,**estimates})
    df['split']=np.select([a,b],['train','validation'],default='test')
    df.loc[~a].to_csv(OUT/'weather_predictions.csv',index=False)
    table=[]
    for name,p in estimates.items():
        table.append(dict(method=name,val_rmse=details(y[b],p[b])['rmse'],**details(y[c],p[c])))
    table=pd.DataFrame(table)
    table.to_csv(OUT/'weather_metrics.csv',index=False)
    print(table.round(5).to_string(index=False))
    # Freeze winner among full-window models only, by validation RMSE.
    winner=table.loc[table.method.isin(['Boost','Ridge','MLP'])].sort_values('val_rmse').iloc[0].method
    test=df[c].copy()
    test['day']=test.date.dt.floor('D')
    sq=pd.DataFrame({n:(test[n]-test.observed)**2 for n in ['Persistence',winner]})
    sq['n']=1
    days=sq.groupby(test.day).sum().values
    rng=np.random.default_rng(SEED)
    boot=days[rng.integers(0,len(days),(3000,len(days)))].sum(1)
    gain=np.sqrt(boot[:,0]/boot[:,2])-np.sqrt(boot[:,1]/boot[:,2])
    print(winner,'RMSE gain 95% CI',np.quantile(gain,[.025,.975]))
    stats={'chosen':winner,'rmse_gain_ci':np.quantile(gain,[.025,.975]).tolist()}
    for name,mask in [('stable',abs(target[c])<=2),('rapid',abs(target[c])>2)]:
        stats[name]={'n':int(mask.sum()),**{m:details(y[c][mask],estimates[m][c][mask])['mae'] for m in ['Persistence',winner]}}
    (OUT/'weather_diagnostics.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':
    run()
