"""Ronda 9: exporta la tabla de rasgos del modelo actual (H,C,P,N) por video a rasgos9.npz, para entrenar redes en otro entorno."""
from ronda4 import *
K=['H','C','P','N']; out={}
for d in D:
    out['X|'+d['id']]=np.hstack([d[k] for k in K]).astype('f4'); out['y|'+d['id']]=d['y']; out['s|'+d['id']]=d['start']
np.savez_compressed('rasgos9.npz',**out); print(len(D),out['X|'+D[0]['id']].shape)
