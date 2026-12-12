"""Ref (v06+ctx+silueta) vs +cnn con 4 semillas; IC95 por bootstrap de ratas de la diferencia (68 videos, una rata fuera)."""
from ronda4 import *
from sklearn.metrics import confusion_matrix
O={}
for n,k in [('ref',['H','C','P']),('+cnn',['H','C','P','N'])]:
    for s in (0,1,2,3):
        _,h=logo(D,k,'bal',seeds=(s,)); O[n,s]=h; show(f'{n} semilla {s} TODOS68 HMM',D,h)
joblib.dump(O,'res_ronda5.joblib')
rs=sorted({d['rat'] for d in D}); cm=lambda o:{r:confusion_matrix(np.concatenate([d['y'] for d in D if d['rat']==r]),np.concatenate([o[d['id']] for d in D if d['rat']==r]),labels=range(5)) for r in rs}
f=lambda m:np.r_[np.trace(m)/m.sum(),2*np.diag(m)/np.maximum(m.sum(0)+m.sum(1),1)]  # acc, F1 por clase
A_={s:cm(O['ref',s]) for s in range(4)}; B_={s:cm(O['+cnn',s]) for s in range(4)}
g=np.random.RandomState(0); out=[]
for _ in range(2000):
    smp=g.choice(rs,len(rs)); s=g.randint(4); a=f(sum(A_[s][r] for r in smp)); b=f(sum(B_[s][r] for r in smp))
    out.append(np.r_[b[0]-a[0],b[1:].mean()-a[1:].mean(),b[1:]-a[1:]])
out=np.array(out); nm=['acc','F1m']+CL
for i,n in enumerate(nm): print(f'dif {n:15s} media {out[:,i].mean():+.3f} IC95 [{np.percentile(out[:,i],2.5):+.3f}, {np.percentile(out[:,i],97.5):+.3f}]')
