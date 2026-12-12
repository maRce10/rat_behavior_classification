from common import *; import joblib,sys,time
from scipy.signal import butter,sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import f1_score,accuracy_score
D=joblib.load('data.joblib')
KP=['Nose','Left_ear','Right_ear','Spine_1','Center','Spine_2','Left_fhip','Right_fhip','Left_bhip','Right_bhip','Tail_base']
for f in glob.glob(B+'videos/*_filtered.csv'):
    k=cl(os.path.basename(f)); d=next((d for d in D if d['id']==k),None)
    if d is None: continue
    t=pd.read_csv(f.replace('_filtered.csv','.csv'),header=[0,1,2]) # sin filtrar: el filtro de mediana de DLC borra movimiento rapido
    q=lambda p,c:pd.to_numeric(t.xs((p,c),axis=1,level=(1,2)).iloc[:,0],errors='coerce').interpolate().bfill().ffill().values
    xy=np.stack([np.c_[q(p,'x'),q(p,'y')] for p in KP],1); lk=np.stack([q(p,'likelihood') for p in KP],1)
    L=np.median(np.linalg.norm(xy[:,3]-xy[:,10],axis=1)); r=(xy-xy[:,[4]])/L
    sos=butter(3,[3,10],'bandpass',fs=30,output='sos'); bp=np.log(1e-6+(sosfiltfilt(sos,r,axis=0)**2).sum(2))
    dd=lambda a,b:np.linalg.norm(r[:,a]-r[:,b],axis=1)
    g=np.c_[bp,lk,dd(0,10),dd(0,5),dd(0,8),dd(0,9),dd(0,6),dd(0,7),dd(0,3),dd(1,2),dd(3,10)]
    s=d['start']; d['G']=np.c_[tuple(np.c_[agg(g,s,w)] for w in (45,91,151))].astype('f4')
    # quietud sostenida: movimiento lento (coordenadas suavizadas) en escalas de 20-60 s y segundos quietos alrededor
    sm=uniform_filter1d(r*0+xy/L,15,axis=0); v=np.linalg.norm(np.diff(sm,axis=0,prepend=sm[:1]),axis=2).mean(1)*30
    lv=np.log(1e-3+v)[:,None]; c=s+22; run=[]
    for th in (.05,.1,.2):
        mv=uniform_filter1d(v,15)>th; i=np.arange(len(v)); last=np.maximum.accumulate(np.where(mv,i,-1)); nx=np.minimum.accumulate(np.where(mv,i,len(v))[::-1])[::-1]
        run+=[np.log1p((c-last[c])/30),np.log1p((nx[c]-c)/30),np.log1p((nx[c]-last[c])/30)]
    d['Q']=np.c_[tuple(np.c_[agg(lv,s,w)] for w in (301,601,1201))+(np.array(run).T,)].astype('f4')
def viterbi(p,st,y_tr,pri,A_):
    e=np.log(p/pri+1e-6); n=len(p); b=np.zeros((n,5),int); s=np.log(pri)+e[0]
    for i in range(1,n):
        T=s[:,None]+(A_ if st[i]-st[i-1]<=15 else np.log(pri)[None]); b[i]=T.argmax(0); s=T.max(0)+e[i]
    o=np.zeros(n,int); o[-1]=s.argmax()
    for i in range(n-1,0,-1): o[i-1]=b[i,o[i]]
    return o
cat=lambda L,k:np.concatenate([d[k] for d in L])
def logo(V,keys,cw,seeds=(0,1)):
    P_={};H_={}
    for r in sorted({d['rat'] for d in V}):
        a=[d for d in V if d['rat']!=r]; b=[d for d in V if d['rat']==r]; X=np.hstack([cat(a,k) for k in keys]); y=cat(a,'y')
        n=np.bincount(y,minlength=5); w={'bal':(len(y)/5/n),'sqrt':(len(y)/5/n)**.5}[cw]
        ms=[HG(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2,early_stopping=False,random_state=s).fit(X,y,sample_weight=w[y]) for s in seeds]
        t=np.ones((5,5))
        for d in a: m=np.diff(d['start'])==5; np.add.at(t,(d['y'][:-1][m],d['y'][1:][m]),1)
        pri=n*w; pri=pri/pri.sum(); A_=np.log(t/t.sum(1,keepdims=True))
        for d in b:
            p=np.mean([m.predict_proba(np.hstack([d[k] for k in keys])) for m in ms],0)
            P_[d['id']]=smooth(p,np.zeros(len(p)),d['start']).argmax(1); H_[d['id']]=viterbi(p,d['start'],None,pri,A_)
    return P_,H_
def show(n,V,o):
    y,p=cat(V,'y'),np.concatenate([o[d['id']] for d in V]); rf=[f1_score(np.concatenate([d['y'] for d in V if d['rat']==r]),np.concatenate([o[d['id']] for d in V if d['rat']==r]),average='weighted') for r in sorted({d['rat'] for d in V})]
    print(f"{n:30s} acc {accuracy_score(y,p):.3f} F1m {f1_score(y,p,average='macro'):.3f} |",*(f'{c[:5]} {v:.2f}' for c,v in zip(CL,f1_score(y,p,average=None,labels=range(5)))),f'| F1pond por rata min {min(rf):.2f} med {np.median(rf):.2f}',flush=True)
if __name__=='__main__':
    A=[d for d in D if not d['test']]; R_={}
    for n,k,cw in [('ronda1',['H','C'],'bal'),('+groom',['H','C','G'],'bal'),('+quietud',['H','C','Q'],'bal'),('+ambas',['H','C','G','Q'],'bal'),('+ambas sqrt',['H','C','G','Q'],'sqrt'),('compacto C+G+Q',['C','G','Q'],'bal')]:
        p,h=logo(A,k,cw); show(n+' suav',A,p); show(n+' HMM',A,h); R_[n]=(p,h)
    joblib.dump(R_,'res_ronda2.joblib')
