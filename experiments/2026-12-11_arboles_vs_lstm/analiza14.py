"""Ronda 14, análisis: modelo actual (hiperparámetros fijos) vs hiperparámetros elegidos de forma anidada.
Mismos 68 videos, rata fuera, 4 semillas, IC bootstrap por rata."""
from analiza10 import *
T14=joblib.load('res_ronda14.joblib')
if __name__=='__main__':
    print('Elección por rata (config, tau, g, F1 interno):')
    for r,e in sorted(T14['eleccion'].items()): print(' ',r,e[:3],round(e[3],3),T14['cf'][e[0]])
    res={}; y=np.concatenate([Y[v] for v in V]); acc={}
    for s in range(4):
        h0=hmm_anidado({v:D10[s,v] for v in V}); h1={v:T14[s,v][1] for v in V}
        for k,h in (('actual (fijos)',h0),('ajustado anidado',h1)):
            res[s,k]=conteos(h,V); acc.setdefault(k,[]).append(np.mean(np.concatenate([h[v] for v in V])==y))
    K=['actual (fijos)','ajustado anidado']
    print('\nF1 macro y por conducta, ventana (V) y episodio (E); promedio de 4 semillas')
    print(f"{'config':20s} V-F1m   acc  "+' '.join(f'{c[:5]:>5s}' for c in CL)+"   E-F1m  "+' '.join(f'{c[:5]:>5s}' for c in CL))
    for k in K:
        m=np.mean([resumen(res[s,k]) for s in range(4)],0)
        print(f'{k:20s} {m[0]:.3f} {np.mean(acc[k]):.3f} '+' '.join(f'{x:5.2f}' for x in m[1:6])+f'   {m[6]:.3f} '+' '.join(f'{x:5.2f}' for x in m[7:12]))
    g=np.random.RandomState(0); out=[]
    for _ in range(2000):
        smp=g.choice(rats,len(rats)); s=g.randint(4)
        a=resumen({i:res[s,K[0]][r] for i,r in enumerate(smp)}); b=resumen({i:res[s,K[1]][r] for i,r in enumerate(smp)})
        out.append(np.r_[b[0]-a[0],b[2]-a[2],b[6]-a[6],b[8]-a[8]])
    out=np.array(out); print('\nAjustado menos actual (IC95 por rata): V-F1m, V-Grooming, E-F1m, E-Grooming')
    print('  '.join(f'{o.mean():+.3f} [{np.percentile(o,2.5):+.3f}, {np.percentile(o,97.5):+.3f}]' for o in out.T))
    joblib.dump(res,'res_ronda14_analisis.joblib')
