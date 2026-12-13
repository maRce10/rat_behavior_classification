"""Ronda 8, etapa 1: mejor modelo (H,C,P,N) + Z = movimiento por zona del cuerpo, flujo óptico y ritmo de la cabeza.
Uso: CIN_EXTRA=... python ronda8.py. Guarda res_ronda8_z.joblib (mismo formato que ronda 7) y la AUC de cada rasgo nuevo."""
import sys
from ronda4 import *
from sklearn.metrics import roc_auc_score
ZN='dif_cab dif_tron dif_cad frac_cab frac_tron frac_cad flujo_cab flujo_tron flujo_cad cab_eje cab_lado cab_avance tras_eje tras_lado tras tex_flujo'.split()
def ritmo(x,st,w):
    """máxima autocorrelación entre 3 y 15 fotogramas (2-10 Hz) y fracción de potencia en 2-8 Hz, en w fotogramas centrados en la ventana"""
    o=np.zeros((len(st),2),'f4'); n=len(x); fq=np.fft.rfftfreq(w,1/30); bd=(fq>=2)&(fq<=8)
    for i,s in enumerate(st):
        c=s+22; a=max(0,c-w//2); seg=x[a:a+w]
        if len(seg)<w: seg=x[max(0,n-w):]
        seg=seg-seg.mean(); v=(seg**2).sum()
        if v<=0: continue
        ac=[(seg[:-l]*seg[l:]).sum()/v for l in range(3,16)]; P=np.abs(np.fft.rfft(seg))**2
        o[i]=max(ac),P[bd].sum()/max(P[1:].sum(),1e-9)
    return o
for d in D:
    z=pd.DataFrame(np.load(f"zonas/{d['id']}.npy")).interpolate().bfill().ffill().fillna(0).values
    z=z[:max(d['start'])+45+151]
    e=np.c_[np.log1p(z[:,:3]),z[:,3:9],z[:,9:16],np.log1p(z[:,0])-np.log1p(z[:,1]),np.log1p(z[:,6])-np.log1p(z[:,7]),np.log1p(z[:,0])-np.log1p(z[:,2])]
    hz=np.log1p(z[:,0]); fz=z[:,6]
    d['Z']=np.c_[tuple(np.c_[agg(e,d['start'],w)] for w in (15,45,151))+(ritmo(hz,d['start'],45),ritmo(hz,d['start'],91),ritmo(fz,d['start'],45),ritmo(fz,d['start'],91))].astype('f4')
if __name__=='__main__':
    y=cat(D,'y'); Zc=cat(D,'Z'); nm=[f'{n}_{s}' for w in (15,45,151) for s in ('m','sd') for n in ZN+['cab-tron','flujo cab-tron','cab-cad']][:0]
    E=len(ZN)+3; names=[f'{n} media w{w}' for w in (15,45,151) for n in ZN+['cab-tron','flujo cab-tron','cab-cad'] for _ in [0]]
    idx=[k*2*E+j for k in range(3) for j in range(E)]   # columnas de medias (agg devuelve media y sd)
    names+=['autocorr cab 45','ritmo cab 45','autocorr cab 91','ritmo cab 91','autocorr flujo 45','ritmo flujo 45','autocorr flujo 91','ritmo flujo 91']; idx+=list(range(6*E,6*E+8))
    for a,c in ((1,2),(1,4),(4,2)):
        m=np.isin(y,[a,c]); au=sorted(((abs(roc_auc_score(y[m]==a,Zc[m,i])-.5)+.5,n) for i,n in zip(idx,names)),reverse=True)[:8]
        print('AUC',CL[a],'vs',CL[c],[(n,round(v,2)) for v,n in au],flush=True)
    K=['H','C','P','N','Z']; out={'y':{d['id']:d['y'] for d in D},'start':{d['id']:d['start'] for d in D},'rat':{d['id']:d['rat'] for d in D}}
    for s in (0,1,2,3):
        for r in sorted({d['rat'] for d in D}):
            a=[d for d in D if d['rat']!=r]; b=[d for d in D if d['rat']==r]; X=np.hstack([cat(a,k) for k in K]); y=cat(a,'y')
            n=np.bincount(y,minlength=5); w=len(y)/5/n
            m=HG(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2,early_stopping=False,random_state=s).fit(X,y,sample_weight=w[y])
            t=np.ones((5,5))
            for d in a: mm=np.diff(d['start'])==5; np.add.at(t,(d['y'][:-1][mm],d['y'][1:][mm]),1)
            pri=n*w; pri=pri/pri.sum(); A_=np.log(t/t.sum(1,keepdims=True))
            for d in b: out[s,d['id']]=(m.predict_proba(np.hstack([d[k] for k in K])),pri,A_)
        print('semilla',s,'lista',flush=True)
    joblib.dump(out,'res_ronda8_z.joblib')
