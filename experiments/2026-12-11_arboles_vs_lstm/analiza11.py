"""Ronda 11, análisis: árboles con DINOv2 (actual) vs DINOv3 vs DINOv2 con recorte rotado; y los tres promediados.
Mismo HMM con peso de Grooming anidado, 68 videos, rata fuera, 4 semillas, IC bootstrap por rata."""
from analiza10 import *
R3=joblib.load('res_ronda11_dino3.joblib'); RR=joblib.load('res_ronda11_dino_rot.joblib')
if __name__=='__main__':
    res={}; y=np.concatenate([Y[v] for v in V]); acc={}
    for s in range(4):
        Pd={v:D10[s,v] for v in V}; P3={v:R3[s,v] for v in V}; Pr={v:RR[s,v] for v in V}
        C={'DINOv2 (actual)':Pd,'DINOv3':P3,'DINOv2 rotado':Pr,'DINOv2 + DINOv2 rotado':{v:((Pd[v][0]+Pr[v][0])/2,Pd[v][1],Pd[v][2]) for v in V},
           'DINOv3 + DINOv2 rotado':{v:((P3[v][0]+Pr[v][0])/2,Pd[v][1],Pd[v][2]) for v in V}}
        for k,P in C.items():
            h=hmm_anidado(P); res[s,k]=conteos(h,V); acc.setdefault(k,[]).append(np.mean(np.concatenate([h[v] for v in V])==y))
        print('semilla',s,'lista',flush=True)
    K=list(C); base=K[0]
    print('\nF1 macro y por conducta, ventana (V) y episodio (E); promedio de 4 semillas')
    print(f"{'config':26s} V-F1m   acc  "+' '.join(f'{c[:5]:>5s}' for c in CL)+"   E-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL))
    for k in K:
        m=np.mean([resumen(res[s,k]) for s in range(4)],0)
        print(f'{k:26s} {m[0]:.3f} {np.mean(acc[k]):.3f} '+' '.join(f'{x:5.2f}' for x in m[1:6])+f'   {m[6]:.3f} '+' '.join(f'{x:5.2f}' for x in m[7:12]))
    g=np.random.RandomState(0)
    print(f'\nDiferencias vs {base} (IC95 bootstrap por rata): V-F1m, V-Grooming, E-F1m, E-Grooming')
    for k in K[1:]:
        out=[]
        for _ in range(2000):
            smp=g.choice(rats,len(rats)); s=g.randint(4)
            a=resumen({i:res[s,base][r] for i,r in enumerate(smp)}); b=resumen({i:res[s,k][r] for i,r in enumerate(smp)})
            out.append(np.r_[b[0]-a[0],b[2]-a[2],b[6]-a[6],b[8]-a[8]])
        out=np.array(out); print(f'{k:26s}'+'  '.join(f'{o.mean():+.3f} [{np.percentile(o,2.5):+.3f}, {np.percentile(o,97.5):+.3f}]' for o in out.T))
    joblib.dump(res,'res_ronda11_analisis.joblib')
