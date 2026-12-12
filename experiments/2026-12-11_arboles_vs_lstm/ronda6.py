"""+R3D-18 (clips de 16 cuadros, Kinetics) sobre la mejor config (ref + cnn). 4 semillas, IC por bootstrap de ratas."""
from ronda4 import *
Z3={d['id']:np.load(f"cnn3d/{d['id']}.npy").astype('f4') for d in D}
g=np.random.RandomState(0); smp=np.vstack([z[g.choice(len(z),min(300,len(z)),replace=False)] for z in Z3.values()])
pc3=PCA(48,random_state=0).fit(smp); print('varianza R3D',round(pc3.explained_variance_ratio_.sum(),2),flush=True)
for d in D:
    f=pc3.transform(Z3[d['id']]); s3=(d['start']+WINDOW_SIZE//2)//4-WINDOW_SIZE//2
    d['V']=np.c_[tuple(np.c_[agg(f,s3,w)] for w in (3,11,37))].astype('f4')
if __name__=='__main__':
  O={}
  for n,k in [('+cnn',['H','C','P','N']),('+cnn+r3d',['H','C','P','N','V']),('+r3d',['H','C','P','V'])]:
      for s in (0,1,2,3):
          _,h=logo(D,k,'bal',seeds=(s,)); O[n,s]=h; show(f'{n} semilla {s} TODOS68 HMM',D,h)
  joblib.dump(O,'res_ronda6.joblib')
  rs=sorted({d['rat'] for d in D}); cm=lambda o:{r:confusion_matrix(np.concatenate([d['y'] for d in D if d['rat']==r]),np.concatenate([o[d['id']] for d in D if d['rat']==r]),labels=range(5)) for r in rs}
  f=lambda m:np.r_[np.trace(m)/m.sum(),2*np.diag(m)/np.maximum(m.sum(0)+m.sum(1),1)]
  for b_ in ('+cnn+r3d','+r3d'):
    A_={s:cm(O['+cnn',s]) for s in range(4)}; B_={s:cm(O[b_,s]) for s in range(4)}; g=np.random.RandomState(0); out=[]
    for _ in range(2000):
        smp=g.choice(rs,len(rs)); s=g.randint(4); a=f(sum(A_[s][r] for r in smp)); b=f(sum(B_[s][r] for r in smp)); out.append(np.r_[b[0]-a[0],b[1:].mean()-a[1:].mean(),b[1:]-a[1:]])
    out=np.array(out); print(f'\n{b_} menos +cnn')
    for i,n in enumerate(['acc','F1m']+CL): print(f'dif {n:15s} media {out[:,i].mean():+.3f} IC95 [{np.percentile(out[:,i],2.5):+.3f}, {np.percentile(out[:,i],97.5):+.3f}]')
