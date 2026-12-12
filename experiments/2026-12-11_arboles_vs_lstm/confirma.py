from ronda2 import *
from sklearn.metrics import confusion_matrix
T=[d for d in D if d['test']]; A=[d for d in D if not d['test']]
R_=joblib.load('res_ronda2.joblib')
p0,_=logo(D,['H','C'],'bal'); _,h1=logo(D,['H','C','Q'],'bal'); joblib.dump((p0,h1),'res_confirma.joblib')
def boot(V,a,b,n=2000):
    rs=sorted({d['rat'] for d in V}); g=np.random.RandomState(0); o=[]
    cm=lambda o_:{r:confusion_matrix(np.concatenate([d['y'] for d in V if d['rat']==r]),np.concatenate([o_[d['id']] for d in V if d['rat']==r]),labels=range(5)) for r in rs}
    ca,cb=cm(a),cm(b); f=lambda m:(np.trace(m)/m.sum(),np.mean(2*np.diag(m)/np.maximum(m.sum(0)+m.sum(1),1)))
    for _ in range(n):
        s=g.choice(rs,len(rs)); o.append(np.r_[f(sum(cb[r] for r in s)),np.subtract(f(sum(cb[r] for r in s)),f(sum(ca[r] for r in s)))])
    print('IC95 bootstrap por rata [acc,F1m,dif acc,dif F1m]',np.percentile(o,[2.5,97.5],axis=0).round(3).tolist())
print('== SELECCION (51 videos)'); boot(A,R_['ronda1'][0],R_['+quietud'][1])
print('== CONFIRMACION (17 videos de test, rata excluida del train)'); show('ronda1 suav',T,p0); show('+quietud HMM',T,h1); boot(T,p0,h1)
print(confusion_matrix(cat(T,'y'),np.concatenate([h1[d['id']] for d in T])))
print('== POR RATA, todos los videos')
for r in sorted({d['rat'] for d in D}):
    V=[d for d in D if d['rat']==r]; y=cat(V,'y'); o=np.concatenate([h1[d['id']] for d in V]); print(r,len(y),'acc %.2f'%accuracy_score(y,o))
h=re_=0; n=0
for d in D:
    g=(d['y']==1); c=np.flatnonzero(np.diff(np.r_[0,g,0])); 
    for a,b in zip(c[::2],c[1::2]): n+=1; h+=(h1[d['id']][a:b]==1).mean()>=.5
print('episodios grooming (a nivel ventana) detectados >=50%:',h,'de',n)
