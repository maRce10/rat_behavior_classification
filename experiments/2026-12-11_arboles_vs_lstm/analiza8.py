"""Ronda 8, análisis. Configuraciones (todas con rata fuera, 4 semillas, 68 videos de evaluación):
  ref      = ronda 7 (+clips), peso de Grooming anidado
  +Z       = + movimiento por zona / flujo óptico / ritmo (ideas 1-3)
  +apilado = segundo modelo de árboles sobre la secuencia de probabilidades de la etapa 1 (idea 4)
  +dur     = duración mínima por conducta, elegida de forma anidada para maximizar el F1 de episodios (idea 5)
Nota: en el apilado, las probabilidades de las ratas de entrenamiento vienen de modelos que sí vieron a la rata evaluada
(no de un anidado completo); la fuga es indirecta y pequeña."""
import joblib,numpy as np,sys
from scipy.ndimage import uniform_filter1d,maximum_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import f1_score
CL=['Desplazamiento','Grooming','Inmovilidad','Rearing','Resting']; G=(1,1.5,2,3,4,6); DT=5/30
REF=joblib.load('res_ronda7_extra.joblib'); ZZ=joblib.load('res_ronda8_z.joblib'); B=joblib.load('res_ronda7_base.joblib')
V=sorted(B['y']); Y=B['y']; ST=REF['start']; RAT=B['rat']; rats=sorted(set(RAT[v] for v in V)); ALL=sorted(REF['y'])
def viterbi(p,st,pri,A_):
    e=np.log(p/pri+1e-6); n=len(p); b=np.zeros((n,5),int); s=np.log(pri)+e[0]
    for i in range(1,n):
        T=s[:,None]+(A_ if st[i]-st[i-1]<=15 else np.log(pri)[None]); b[i]=T.argmax(0); s=T.max(0)+e[i]
    o=np.zeros(n,int); o[-1]=s.argmax()
    for i in range(n-1,0,-1): o[i-1]=b[i,o[i]]
    return o
def hmm_anidado(P):
    """P[v]=(p,pri,A). Devuelve predicciones con factor de Grooming elegido por rata con las demás ratas."""
    pr={g:{v:viterbi((lambda q:q/q.sum(1,keepdims=True))(P[v][0]*np.r_[1,g,1,1,1]),ST[v],P[v][1],P[v][2]) for v in V} for g in G}; o={}
    for r in rats:
        ot=[v for v in V if RAT[v]!=r]; yt=np.concatenate([Y[v] for v in ot])
        gb=max(G,key=lambda g:f1_score(yt,np.concatenate([pr[g][v] for v in ot]),average='macro'))
        for v in V:
            if RAT[v]==r: o[v]=pr[gb][v]
    return o
# ---------- apilado
def ctx(p,st):
    lp=np.log(p+1e-4); f=[p,lp]
    for w in (9,31,61): f.append(uniform_filter1d(p,w,axis=0,mode='nearest'))
    f.append(maximum_filter1d(p,31,axis=0,mode='nearest'))
    pre=uniform_filter1d(p,31,axis=0,mode='nearest',origin=15); post=uniform_filter1d(p,31,axis=0,mode='nearest',origin=-15)
    f+= [pre,post,post-pre]; return np.hstack(f).astype('f4')
def apilar(R,s):
    F={v:ctx(R[s,v][0],ST[v]) for v in ALL}; out={}
    for r in rats:
        a=[v for v in ALL if RAT.get(v,R['rat'][v])!=r]; X=np.vstack([F[v] for v in a]); y=np.concatenate([R['y'][v] for v in a])
        n=np.bincount(y,minlength=5); w=len(y)/5/n
        m=HG(max_iter=150,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=5,early_stopping=False,random_state=s).fit(X,y,sample_weight=w[y])
        for v in V:
            if RAT[v]==r: out[v]=(m.predict_proba(F[v]),R[s,v][1],R[s,v][2])
    return out
# ---------- duración mínima
def bouts_idx(seq,st):
    o=[];i=0
    while i<len(seq):
        j=i
        while j+1<len(seq) and seq[j+1]==seq[i] and st[j+1]-st[j]<=15: j+=1
        o.append((i,j)); i=j+1
    return o
def dur_min(seq,st,p,d):
    seq=seq.copy()
    for _ in range(200):
        bt=bouts_idx(seq,st); cand=[(j-i+1,k) for k,(i,j) in enumerate(bt) if j-i+1<d[seq[i]] and len(bt)>1]
        if not cand: break
        _,k=min(cand); i,j=bt[k]; nb=[]
        if k>0 and st[i]-st[bt[k-1][1]]<=15: nb.append(seq[bt[k-1][1]])
        if k<len(bt)-1 and st[bt[k+1][0]]-st[j]<=15: nb.append(seq[bt[k+1][0]])
        if not nb: d=d.copy(); d[seq[i]]=0; continue   # aislado: se deja
        seq[i:j+1]=max(nb,key=lambda c:p[i:j+1,c].mean())
    return seq
DG=(0,3,6,9,12,18)   # ventanas (x 1/6 s)
# ---------- medidas
def bouts(y,st,c): return [(st[i],st[j]+5) for i,j in bouts_idx(y,st) if y[i]==c]
def match(A,P_,thr=.5):
    used=set(); tp=0
    for a in A:
        best=None;bi=0
        for j,p in enumerate(P_):
            if j in used: continue
            inter=max(0,min(a[1],p[1])-max(a[0],p[0])); iou=inter/(max(a[1],p[1])-min(a[0],p[0]))
            if iou>bi: bi,best=iou,j
        if best is not None and bi>=thr: used.add(best); tp+=1
    return np.array([tp,len(A),len(P_)])
def conteos(pred,vv):
    """por rata: matriz de confusión de ventanas y conteos de episodios (tp,nA,nP) por clase"""
    from sklearn.metrics import confusion_matrix
    o={}
    for r in rats:
        w=[v for v in vv if RAT[v]==r]
        if not w: continue
        cm=confusion_matrix(np.concatenate([Y[v] for v in w]),np.concatenate([pred[v] for v in w]),labels=range(5))
        ep=np.array([sum(match(bouts(Y[v],ST[v],c),bouts(pred[v],ST[v],c)) for v in w) for c in range(5)])
        o[r]=(cm,ep)
    return o
def resumen(cn):
    cm=sum(x[0] for x in cn.values()); ep=sum(x[1] for x in cn.values())
    f=2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1); P=ep[:,0]/np.maximum(ep[:,2],1); Rr=ep[:,0]/np.maximum(ep[:,1],1); fe=2*P*Rr/np.maximum(P+Rr,1e-9)
    return np.r_[f.mean(),f,fe.mean(),fe,Rr[1]]
def con_dur(pred,P):
    """cada conducta por separado: d_c elegido con las demás ratas maximizando el F1 macro de episodios (las otras conductas sin
    duración mínima); luego se aplican todas juntas a la rata evaluada"""
    pre={}
    for c in range(5):
        for dc in DG:
            dd=np.zeros(5,int); dd[c]=dc; pre[c,dc]=conteos({v:dur_min(pred[v],ST[v],P[v][0],dd) for v in V},V)
    o={}; ch=[]
    for r in rats:
        d=np.array([DG[int(np.argmax([resumen({q:x for q,x in pre[c,dc].items() if q!=r})[6] for dc in DG]))] for c in range(5)]); ch.append(d)
        for v in V:
            if RAT[v]==r: o[v]=dur_min(pred[v],ST[v],P[v][0],d)
    return o,np.array(ch)
if __name__=='__main__':
    res={}; durs={}
    for s in range(4):
        Pr={v:REF[s,v] for v in V}; Pz={v:ZZ[s,v] for v in V}
        stg={'ref':Pr,'+Z':Pz,'ref+apilado':apilar(REF,s),'+Z+apilado':apilar(ZZ,s)}
        for k,P in stg.items():
            h=hmm_anidado(P); res[s,k]=conteos(h,V)
            hd,ch=con_dur(h,P); res[s,k+'+dur']=conteos(hd,V); durs[s,k]=ch
        print('semilla',s,'lista',flush=True)
    joblib.dump(dict(res=res,durs=durs),'res_ronda8_analisis.joblib')
    K=['ref','+Z','ref+apilado','+Z+apilado']; K=K+[k+'+dur' for k in K]
    print('\nF1 macro y por conducta, ventana (V) y episodio (E); promedio de 4 semillas')
    print(f"{'config':20s} V-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL)+"   E-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL)+'  epGroom-recall')
    for k in K:
        m=np.mean([resumen(res[s,k]) for s in range(4)],0)
        print(f'{k:20s} {m[0]:.3f} '+' '.join(f'{x:5.2f}' for x in m[1:6])+f'   {m[6]:.3f} '+' '.join(f'{x:5.2f}' for x in m[7:12])+f'  {m[12]:.2f}')
    print('\nDuración mínima elegida (s), mediana entre ratas y semillas:')
    for k in ['ref','+Z','ref+apilado','+Z+apilado']: print(f'{k:14s}',dict(zip(CL,(np.median(np.vstack([durs[s,k] for s in range(4)]),0)*DT).round(2))))
    g=np.random.RandomState(0)
    print('\nDiferencias vs ref (IC95 bootstrap por rata): V-F1m, V-Grooming, E-F1m, E-Grooming')
    for k in K[1:]:
        out=[]
        for _ in range(2000):
            smp=g.choice(rats,len(rats)); s=g.randint(4)
            a=resumen({i:res[s,'ref'][r] for i,r in enumerate(smp)}); b=resumen({i:res[s,k][r] for i,r in enumerate(smp)})
            out.append(np.r_[b[0]-a[0],b[2]-a[2],b[6]-a[6],b[8]-a[8]])
        out=np.array(out); print(f'{k:20s}'+'  '.join(f'{o.mean():+.3f} [{np.percentile(o,2.5):+.3f}, {np.percentile(o,97.5):+.3f}]' for o in out.T))
