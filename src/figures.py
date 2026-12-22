"""Draw every paper chart from saved predictions; no interactive backend needed."""
from common import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, dates as md
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.font_manager as fm
from sklearn.metrics import precision_recall_curve
from scipy.ndimage import zoom

teal,red,navy,gold,gray='#00766e','#c0452e','#173554','#C7821E','#5D7286'
blue='#3568aa'
font='DejaVu Serif'
with zipfile.ZipFile(DATA/'course-report-template.zip') as z:
    for name in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
        target=CACHE/name
        target.write_bytes(z.read('fonts/'+name))
        fm.fontManager.addfont(target)
    font=fm.FontProperties(fname=CACHE/'times.ttf').get_name()
plt.rcParams.update({'font.family':font,'font.size':7.5,'axes.labelsize':7.5,'legend.fontsize':7.5,
       'mathtext.cal':font,'mathtext.sf':font,'mathtext.tt':font,'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','axes.titlesize':7.5,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
       'axes.edgecolor':'#90a2b0','axes.linewidth':.55,'axes.labelcolor':navy,'text.color':navy,
       'xtick.color':navy,'ytick.color':navy,'xtick.major.size':2,'ytick.major.size':2,
       'legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True,'lines.linewidth':1.1})
def save(f,stem):
    f.savefig(FIG/(stem+'.pdf'),dpi=340,bbox_inches='tight',pad_inches=.025,
              metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)

def grid(a,axis='y'):
    a.grid(which='major',axis=axis,color='#dbe4e9',linewidth=.45)

def cluster():
    d=pd.read_csv(OUT/'cluster_predictions.csv')
    f,(a,b)=plt.subplots(2,1,figsize=(3.22,3.25),height_ratios=(1.55,1),layout='constrained')
    grid(a,'both')
    for (n,g),col in zip(d.groupby('label'),[teal,red,navy,blue,gold,'#904f87']):
        a.scatter(g.PC1,g.PC2,s=3,color=col,alpha=.58,linewidth=0,rasterized=True)
        a.annotate(n.title(),(g.PC1.mean(),g.PC2.mean()),xytext=(0,10 if n not in ['pill','tile'] else -15),
                   textcoords='offset points',ha='center',color=col,weight='bold')
    a.set(xlim=(-1,1.12),ylim=(-1.02,1.1),xlabel='PC 1',ylabel='PC 2')
    a.set_title('(a)  Fusion features, original images',loc='left')
    stress=pd.read_csv(OUT/'cluster_repeated.csv').groupby(['feature','perturb_seed']).acc.mean().groupby(level=0).agg(['mean','std']).loc[['Color','HOG','Fusion','PCAConv']]
    b.barh(range(4),stress['mean'],xerr=stress['std'],color=[gray,gray,blue,teal],height=.60,
           error_kw={'ecolor':navy,'capsize':1.5,'elinewidth':.7})
    for i,x in enumerate(stress['mean']):
        b.text(x+.05,i,f'{x*100:.1f}%',va='center')
    b.set(yticks=range(4),yticklabels=stress.index,xlim=(0,1.18),xticks=[0,.25,.50,.75,1])
    b.set_title('(b)  Accuracy over five perturbation sets',loc='left')
    grid(b,'x')
    save(f,'cluster')

def patches():
    f,axs=plt.subplots(2,4,figsize=(3.30,1.94))
    f.subplots_adjust(left=0,right=1,top=.9,bottom=.13,wspace=.05,hspace=.04)
    with zipfile.ZipFile(DATA/'Image_Anomaly_Detection.zip') as z:
        for i,(name,n) in enumerate([('hazelnut',4),('hazelnut',26),('zipper',9),('zipper',40)]):
            data=pd.read_csv(OUT/(name+'_scores.csv'))
            idx=data.index[data.id.str.endswith(f'/{n:03d}.png')][0]
            raw=image(z,'Image_Anomaly_Detection/'+data.id[idx],size=320)
            heat=np.load(OUT/(name+'_patches.npz'))['maps'][idx]
            tau=threshold(pd.read_csv(OUT/(name+'_calibration.csv')).KNN)
            hi=data.KNN[idx]>tau
            assert data.label[idx]==1
            axs[0,i].imshow(raw)
            axs[0,i].set_title(('H' if name=='hazelnut' else 'Z')+f'{n:03d}',pad=2)
            axs[1,i].imshow(zoom(heat,10,order=1)/tau,vmin=0,vmax=1.3,cmap='inferno')
            axs[1,i].text(.5,-.14,('TP' if hi else 'FN')+f'  {data.KNN[idx]/tau:.2f}',color=teal if hi else red,
                          ha='center',va='center',transform=axs[1,i].transAxes,weight='bold')
    for a in axs.flat: a.axis('off')
    save(f,'patches')

def weather():
    d=pd.read_csv(OUT/'weather_predictions.csv',parse_dates=['date']).query("split=='test'")
    f,ax=plt.subplots(2,1,figsize=(3.27,2.85),layout='constrained',height_ratios=(1.2,1))
    for j,a in enumerate(ax):
        sub=d[(d.date>='2020-06-18 00:00')&(d.date<='2020-06-18 12:00')] if j==0 else d[(d.date>='2020-06-18 04:00')&(d.date<='2020-06-18 06:00')]
        a.plot(sub.date,sub.observed,color=navy,marker='o' if j else None,ms=2.7,label='Observed')
        a.plot(sub.date,sub.Boost,color=red,ls='--',marker='s' if j else None,ms=2.2,label='Boost')
        a.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
        a.xaxis.set_major_locator(md.HourLocator(interval=2) if not j else md.MinuteLocator(byminute=[0,20,40]))
        a.set_xlim(sub.date.min(),sub.date.max())
        a.set_ylabel('CO$_2$ (ppm)')
        grid(a)
    ax[0].axvspan(pd.Timestamp('2020-06-18 04:00'),pd.Timestamp('2020-06-18 06:00'),alpha=.13,color=gold,lw=0)
    ax[0].legend(loc='upper right',borderaxespad=.08)
    ax[0].set_title('(a)  18 June 2020, first 12 hours',loc='left')
    ax[1].set_title('(b)  Largest absolute forecast error',loc='left')
    ax[1].axvline(pd.Timestamp('2020-06-18 04:50'),ls=':',lw=.75,color=gray)
    save(f,'weather')

def thyroid():
    d=pd.read_csv(OUT/'thyroid_scores.csv')
    m=pd.read_csv(OUT/'thyroid_metrics.csv').set_index('method')
    f,(a,b)=plt.subplots(2,1,figsize=(3.25,3.35),layout='constrained',height_ratios=(1.5,1))
    for k,c in [('RobustKNN',teal),('IForest',blue),('LOF',red)]:
        p,r,_=precision_recall_curve(d.label,d[k])
        a.step(r,p,where='post',color=c,label=k,lw=1)
    a.axhline(d.label.mean(),color=gray,ls='--',lw=.6)
    a.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.01),ylim=(0,1.04))
    grid(a)
    a.legend(loc='lower left',bbox_to_anchor=(0,.05))
    a.set_title('(a)  Precision and recall',loc='left')
    vals=[m.loc['KNN','ap']-m.loc[f'Drop{i}','ap'] for i in range(1,7)]
    b.bar(range(1,7),vals,width=.56,color=[red if i==2 else teal for i in range(1,7)])
    b.axhline(0,color=navy,lw=.55)
    b.set(xticks=range(1,7),xticklabels=['F'+str(i) for i in range(1,7)],ylabel='AP loss',ylim=(-.07,.43))
    b.set_title('(b)  Removing one feature at a time',loc='left')
    for i,t in enumerate(vals,1):
        b.text(i,t+.016 if t>=0 else t-.012,f'{t:+.3f}',va='bottom' if t>=0 else 'top',ha='center',fontsize=7.5)
    grid(b)
    save(f,'thyroid')

def cross():
    names=['hazelnut','zipper','thyroid']
    cols=[teal,red,blue]
    fig,axes=plt.subplots(2,1,figsize=(3.27,2.97),layout='constrained')
    t=pd.read_csv(OUT/'cross_sensitivity.csv')
    for name,c,mark in zip(names,cols,['o','s','^']):
        g=t[t.domain==name]
        for ax,col in zip(axes,['recall','fpr']):
            ax.plot(g.alpha*100,g[col]*100,marker=mark,ms=3,label=name.title(),color=c)
            ax.set(xticks=[2.5,5,10,15],xlim=(2,15.5))
            grid(ax)
    axes[0].set(ylabel='Recall (%)',ylim=(8,105))
    axes[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0),columnspacing=1.15,handlelength=1.5)
    axes[1].set(ylabel='False positives (%)',xlabel='Nominal tail probability (%)',ylim=(-1.6,21.5))
    axes[1].plot([2.5,15],[2.5,15],ls=':',color=gray,lw=.8)
    save(fig,'cross')

if __name__=='__main__':
    cluster()
    patches()
    weather()
    thyroid()
    cross()
