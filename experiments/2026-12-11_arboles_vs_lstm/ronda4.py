from ronda3 import *   # carga D con H,C,Q,P (silueta)
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import os
IMG=os.environ.get('IMG','cnn'); W_=2048 if IMG=='dino_l' else 1536 if IMG.startswith('dino') else 1280   # IMG=dino: rasgos de DINOv2 (ronda 10) en vez de EfficientNetV2
Z={d['id']:np.load(f"{IMG}/{d['id']}.npy").astype('f4') for d in D}
# PCA no supervisada por corriente (apariencia / movimiento), ajustada con una muestra de fotogramas de todos los videos
g=np.random.RandomState(0); smp=np.vstack([z[g.choice(len(z),min(600,len(z)),replace=False)] for z in Z.values()])
pc=[PCA(32,random_state=0).fit(smp[:,s]) for s in (slice(0,W_),slice(W_,2*W_))]
print('varianza explicada',[round(p.explained_variance_ratio_.sum(),2) for p in pc],flush=True)
for d in D:
    z=Z[d['id']]; f=np.c_[pc[0].transform(z[:,:W_]),pc[1].transform(z[:,W_:])]
    d['N']=np.c_[tuple(np.c_[agg(f,d['start'],w)] for w in (15,45,151))].astype('f4')
if __name__=='__main__':
  A=[d for d in D if not d['test']]; T=[d for d in D if d['test']]; out={}
  for n,k in [('ref (v06+ctx+silueta)',['H','C','P']),('+cnn',['H','C','P','N']),('solo cnn+ctx',['C','N'])]:
      p,h=logo(D,k,'bal',seeds=(0,)); out[n]=h
      show(n+' SEL51 HMM',A,h); show(n+' CONF17 HMM',T,h); show(n+' TODOS68 HMM',D,h)
  y=cat(D,'y')
  for n in out: print(n); print(confusion_matrix(y,np.concatenate([out[n][d['id']] for d in D])))
  for n in out:
      h_=c_=0
      for d in D:
          gg=(d['y']==1); c=np.flatnonzero(np.diff(np.r_[0,gg,0]))
          for a,b in zip(c[::2],c[1::2]): c_+=1; h_+=(out[n][d['id']][a:b]==1).mean()>=.5
      print(n,'episodios de grooming detectados (>=50% de ventanas):',h_,'de',c_)
