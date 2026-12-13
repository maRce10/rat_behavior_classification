"""Acuerdo entre anotadoras (Anotador 1 vs anotador 2) en los mismos clips, a nivel fotograma y a nivel ventana (como el modelo)."""
from common import *
from sklearn.metrics import cohen_kappa_score,f1_score,confusion_matrix
E_=os.path.dirname(os.path.abspath(__file__))+'/etiquetas_drive/'
k=lambda f:cl(os.path.splitext(os.path.basename(f))[0])
al={k(f):f for f in glob.glob(E_+'anotador1/*.csv')}; si={k(f):f for f in glob.glob(E_+'anotador2/*.csv')}; ours={k(f):f for f in glob.glob(B+'labels/*.csv')}
import hashlib; h=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest()
same=sum(h(al[c])==h(ours[c]) for c in al if c in ours); print('anotador 1 = nuestras etiquetas (archivo identico):',same,'de',len(set(al)&set(ours)))
both=sorted(set(al)&set(si)&set(ours)); print('clips con ambas y en nuestro dataset:',len(both))
fa,fs,wa,ws=[],[],[],[]
def win(fl):
    o=[]
    for a in range(0,len(fl)-WINDOW_SIZE,STEP_SIZE):
        l,q=Counter(fl[a:a+WINDOW_SIZE]).most_common(1)[0]; o.append(l if q/WINDOW_SIZE>=.5 else 'mixed')
    return np.array(o)
for c in both:
    a,s=frame_labels(al[c]),frame_labels(si[c]); n=min(len(a),len(s)); a,s=a[:n],s[:n]; m=np.isin(a,CL)&np.isin(s,CL); fa+=list(a[m]); fs+=list(s[m])
    x,z=win(a),win(s); m=np.isin(x,CL)&np.isin(z,CL); wa+=list(x[m]); ws+=list(z[m])
for nm,x,z in (('fotograma',fa,fs),('ventana 1,5 s',wa,ws)):
    x,z=np.array(x),np.array(z); print(f'\n== {nm}: n={len(x)} acuerdo {np.mean(x==z):.3f} kappa {cohen_kappa_score(x,z):.3f} F1 macro (Anotador 2 vs anotador 1) {f1_score(x,z,average="macro"):.3f}')
    print(dict(zip(CL,f1_score(x,z,labels=CL,average=None).round(2)))); print('filas=anotador 1, columnas=anotador 2', CL); print(confusion_matrix(x,z,labels=CL))
