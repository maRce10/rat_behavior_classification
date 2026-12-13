"""Ronda 10, análisis: EfficientNetV2 (actual) vs DINOv2 como red de imagen, con árboles solos y con árboles + red temporal.
Mismo HMM con peso de Grooming anidado, mismos 68 videos, rata fuera, 4 semillas, IC bootstrap por rata."""
from analiza9 import *
D10=joblib.load('res_ronda10_dino.joblib'); T10=np.load('prob9_tcn_dino.npz')
if __name__=='__main__':
    res={}
    for s in range(4):
        Pr={v:REF[s,v] for v in V}; Pt=red('tcn',s)
        Pd={v:D10[s,v] for v in V}; Ptd={v:(T10[f'{s}|{v}'],U,Atr[RAT[v]]) for v in V}
        av=lambda A,B:{v:((A[v][0]+B[v][0])/2,A[v][1],A[v][2]) for v in V}
        C={'EfficientNet: árboles':Pr,'DINOv2: árboles':Pd,'EfficientNet: árboles + red temporal (actual)':av(Pr,Pt),'DINOv2: árboles + red temporal':av(Pd,Ptd),
           'las dos: 4 modelos promediados':{v:((Pr[v][0]+Pt[v][0]+Pd[v][0]+Ptd[v][0])/4,Pr[v][1],Pr[v][2]) for v in V}}
        for k,P in C.items(): res[s,k]=conteos(hmm_anidado(P),V)
        print('semilla',s,'lista',flush=True)
    K=list(C); base='EfficientNet: árboles + red temporal (actual)'
    print('\nF1 macro y por conducta, ventana (V) y episodio (E); promedio de 4 semillas')
    print(f"{'config':46s} V-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL)+"   E-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL))
    for k in K:
        m=np.mean([resumen(res[s,k]) for s in range(4)],0)
        print(f'{k:46s} {m[0]:.3f} '+' '.join(f'{x:5.2f}' for x in m[1:6])+f'   {m[6]:.3f} '+' '.join(f'{x:5.2f}' for x in m[7:12]))
    g=np.random.RandomState(0)
    for ref_,comp in (('EfficientNet: árboles',['DINOv2: árboles']),(base,['DINOv2: árboles + red temporal','las dos: 4 modelos promediados'])):
        print(f'\nDiferencias vs {ref_} (IC95 bootstrap por rata): V-F1m, V-Grooming, E-F1m, E-Grooming')
        for k in comp:
            out=[]
            for _ in range(2000):
                smp=g.choice(rats,len(rats)); s=g.randint(4)
                a=resumen({i:res[s,ref_][r] for i,r in enumerate(smp)}); b=resumen({i:res[s,k][r] for i,r in enumerate(smp)})
                out.append(np.r_[b[0]-a[0],b[2]-a[2],b[6]-a[6],b[8]-a[8]])
            out=np.array(out); print(f'{k:46s}'+'  '.join(f'{o.mean():+.3f} [{np.percentile(o,2.5):+.3f}, {np.percentile(o,97.5):+.3f}]' for o in out.T))
    joblib.dump(res,'res_ronda10_analisis.joblib')
