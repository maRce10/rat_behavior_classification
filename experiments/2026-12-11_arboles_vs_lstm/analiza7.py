"""Ronda 7: (a) + clips recuperados 13 y 17; (b) factor para Grooming antes del HMM, elegido de forma anidada
(para cada rata evaluada se elige con las demás ratas). Se evalúa sobre los mismos 68 videos."""
import joblib,numpy as np
from sklearn.metrics import f1_score,precision_recall_fscore_support as prf
CL=['Desplazamiento','Grooming','Inmovilidad','Rearing','Resting']; G=(1,1.5,2,3,4,6)
def viterbi(p,st,pri,A_):
    e=np.log(p/pri+1e-6); n=len(p); b=np.zeros((n,5),int); s=np.log(pri)+e[0]
    for i in range(1,n):
        T=s[:,None]+(A_ if st[i]-st[i-1]<=15 else np.log(pri)[None]); b[i]=T.argmax(0); s=T.max(0)+e[i]
    o=np.zeros(n,int); o[-1]=s.argmax()
    for i in range(n-1,0,-1): o[i-1]=b[i,o[i]]
    return o
def pred(R,s,v,g): p,pri,A_=R[s,v]; p=p.copy(); p[:,1]*=g; return viterbi(p/p.sum(1,keepdims=True),R['start'][v],pri,A_)
B=joblib.load('res_ronda7_base.joblib'); E=joblib.load('res_ronda7_extra.joblib'); V=sorted(B['y']); y=np.concatenate([B['y'][v] for v in V])
rats=sorted(set(B['rat'].values()))
def evalua(R,tag):
    res={}
    for s in range(4):
        P={g:{v:pred(R,s,v,g) for v in V} for g in G}
        for g in (1,): res[s,'g=1']=np.concatenate([P[1][v] for v in V])
        # anidado
        o={}
        for r in rats:
            ot=[v for v in V if B['rat'][v]!=r]; yt=np.concatenate([B['y'][v] for v in ot])
            gb=max(G,key=lambda g:f1_score(yt,np.concatenate([P[g][v] for v in ot]),average='macro'))
            for v in V:
                if B['rat'][v]==r: o[v]=P[gb][v]
        res[s,'anidado']=np.concatenate([o[v] for v in V])
        for g in G: res[s,f'fijo {g}']=np.concatenate([P[g][v] for v in V])
    for k in ['g=1','anidado']+[f'fijo {g}' for g in G]:
        R_=np.array([prf(y,res[s,k],labels=range(5),zero_division=0)[:3] for s in range(4)]).mean(0); f=np.array([f1_score(y,res[s,k],average='macro') for s in range(4)])
        print(f'{tag:6s} {k:9s} F1m {f.mean():.3f} (±{f.std():.3f}) acc {np.mean([np.mean(res[s,k]==y) for s in range(4)]):.3f} | Groom P {R_[0,1]:.2f} R {R_[1,1]:.2f} F1 {R_[2,1]:.2f} | '+' '.join(f'{c[:5]} {R_[2,i]:.2f}' for i,c in enumerate(CL)))
    return res
rb=evalua(B,'base'); re_=evalua(E,'+clips')
for k in ('g=1','anidado'):
    print(f'\nTabla final ({k}, +clips si mejora):')
import sys
best=re_; k='anidado'; R_=np.array([prf(y,best[s,k],labels=range(5))[:3] for s in range(4)]); m=R_.mean(0)
for i,c in enumerate(CL): print(f'{c:15s} prec {m[0,i]:.2f} recall {m[1,i]:.2f} F1 {m[2,i]:.2f}')
# IC por rata de la diferencia (+clips, anidado) - (base, g=1)
from sklearn.metrics import confusion_matrix
yr={r:np.concatenate([B['y'][v] for v in V if B['rat'][v]==r]) for r in rats}; idx={}; c=0
for v in V: idx[v]=slice(c,c+len(B['y'][v])); c+=len(B['y'][v])
def cms(p): return {r:confusion_matrix(yr[r],np.concatenate([p[idx[v]] for v in V if B['rat'][v]==r]),labels=range(5)) for r in rats}
f=lambda m:np.r_[np.trace(m)/m.sum(),2*np.diag(m)/np.maximum(m.sum(0)+m.sum(1),1)]
for (a,ka),(b,kb),n in [((rb,'g=1'),(re_,'g=1'),'+clips'),((rb,'g=1'),(rb,'anidado'),'peso Grooming'),((rb,'g=1'),(re_,'anidado'),'ambos')]:
    A_={s:cms(a[s,ka]) for s in range(4)}; B_={s:cms(b[s,kb]) for s in range(4)}; g_=np.random.RandomState(0); out=[]
    for _ in range(2000):
        smp=g_.choice(rats,len(rats)); s=g_.randint(4); x=f(sum(A_[s][r] for r in smp)); z=f(sum(B_[s][r] for r in smp)); out.append(np.r_[z[1:].mean()-x[1:].mean(),z[2]-x[2]])
    out=np.array(out); print(f'{n:14s} dif F1m {out[:,0].mean():+.3f} [{np.percentile(out[:,0],2.5):+.3f}, {np.percentile(out[:,0],97.5):+.3f}]  dif Grooming {out[:,1].mean():+.3f} [{np.percentile(out[:,1],2.5):+.3f}, {np.percentile(out[:,1],97.5):+.3f}]')
