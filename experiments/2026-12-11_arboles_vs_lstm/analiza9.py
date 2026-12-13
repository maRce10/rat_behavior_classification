"""Ronda 9, análisis: árboles (modelo actual) vs red densa (mlp) vs red convolucional temporal (tcn), y promedio árboles+tcn.
Mismo suavizado HMM con peso de Grooming anidado, mismos 68 videos, rata fuera, 4 semillas, IC bootstrap por rata."""
from analiza8 import *
P9={m:np.load(f'prob9_{m}.npz') for m in ('mlp','tcn')}
# matriz de transición por rata evaluada (de los videos de entrenamiento), como en la ronda 7
Atr={}
for r in rats:
    t=np.ones((5,5))
    for v in ALL:
        if REF['rat'][v]==r: continue
        y=REF['y'][v]; mm=np.diff(ST[v])==5; np.add.at(t,(y[:-1][mm],y[1:][mm]),1)
    Atr[r]=np.log(t/t.sum(1,keepdims=True))
U=np.full(5,.2)
def red(m,s): return {v:(P9[m][f'{s}|{v}'],U,Atr[RAT[v]]) for v in V}
def argmax(P): return {v:P[v][0].argmax(1) for v in V}
if __name__=='__main__':
    res={}
    for s in range(4):
        Pr={v:REF[s,v] for v in V}; Pm=red('mlp',s); Pt=red('tcn',s)
        Pe={v:((Pr[v][0]+Pt[v][0])/2,Pr[v][1],Pr[v][2]) for v in V}
        for k,P in (('árboles (actual)',Pr),('red densa',Pm),('red temporal',Pt),('árboles + red temporal',Pe)):
            res[s,k]=conteos(hmm_anidado(P),V)
        res[s,'red temporal sin HMM']=conteos(argmax(Pt),V); res[s,'árboles sin HMM']=conteos(argmax(Pr),V)
        print('semilla',s,'lista',flush=True)
    K=['árboles (actual)','red densa','red temporal','árboles + red temporal','árboles sin HMM','red temporal sin HMM']
    print('\nF1 macro y por conducta, ventana (V) y episodio (E); promedio de 4 semillas')
    print(f"{'config':24s} V-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL)+"   E-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL))
    for k in K:
        m=np.mean([resumen(res[s,k]) for s in range(4)],0)
        print(f'{k:24s} {m[0]:.3f} '+' '.join(f'{x:5.2f}' for x in m[1:6])+f'   {m[6]:.3f} '+' '.join(f'{x:5.2f}' for x in m[7:12]))
    g=np.random.RandomState(0)
    print('\nDiferencias vs árboles (IC95 bootstrap por rata): V-F1m, V-Grooming, E-F1m, E-Grooming')
    for k in K[1:4]:
        out=[]
        for _ in range(2000):
            smp=g.choice(rats,len(rats)); s=g.randint(4)
            a=resumen({i:res[s,K[0]][r] for i,r in enumerate(smp)}); b=resumen({i:res[s,k][r] for i,r in enumerate(smp)})
            out.append(np.r_[b[0]-a[0],b[2]-a[2],b[6]-a[6],b[8]-a[8]])
        out=np.array(out); print(f'{k:24s}'+'  '.join(f'{o.mean():+.3f} [{np.percentile(o,2.5):+.3f}, {np.percentile(o,97.5):+.3f}]' for o in out.T))
