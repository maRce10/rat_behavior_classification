"""Builds the CSV tables and figures of the website from the experiment results.
Run with the Python environment used for the experiments (needs numpy, pandas, joblib, opencv, matplotlib)."""
import os, re, glob, unicodedata, joblib, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); WEB = os.path.dirname(HERE)
EXP = os.path.join(os.path.dirname(WEB), 'experiments', '2026-12-11_arboles_vs_lstm')
DATA = '/home/m/Dropbox/Projects/CIN-2/'          # videos and pose files (not in the repository)
OUT = os.path.join(WEB, 'data'); FIG = os.path.join(WEB, 'figures')
EN = ['Locomotion', 'Grooming', 'Immobility', 'Rearing', 'Resting']; DT = 5 / 30
R = joblib.load(os.path.join(EXP, 'res_niveles.joblib')); V = sorted(R['ref'])

# ---- dataset summary
rows = []
for c in range(5):
    secs = sum(np.sum(R['ref'][v] == c) for v in V) * DT
    vids = sum(np.any(R['ref'][v] == c) for v in V)
    rows.append(dict(behavior=EN[c], minutes=secs / 60, share=0, videos=vids))
d = pd.DataFrame(rows); d['share'] = d.minutes / d.minutes.sum(); d.to_csv(f'{OUT}/behavior_time.csv', index=False)
L = np.array([len(R['ref'][v]) * DT for v in V])
pd.DataFrame([dict(videos=len(V), animals=len(set(R['rat'].values())), minutes=L.sum() / 60, median_s=np.median(L), min_s=L.min(), max_s=L.max(),
                   two_annotators=len(R['hum']))]).to_csv(f'{OUT}/dataset_summary.csv', index=False)

# ---- agreement at four levels
lv = []
for src, nm in (('mod68', 'Model, all 68 videos'), ('mod45', 'Model'), ('hum45', 'Second annotator')):
    for c, k in zip(EN, ['Desplazamiento', 'Grooming', 'Inmovilidad', 'Rearing', 'Resting']):
        lv.append(dict(source=nm, behavior=c, **R[src][k]))
pd.DataFrame(lv).to_csv(f'{OUT}/agreement_levels.csv', index=False)

# ---- per animal (model, seed 0)
pr = []
for r in sorted(set(R['rat'].values())):
    vv = [v for v in V if R['rat'][v] == r]; y = np.concatenate([R['ref'][v] for v in vv]); p = np.concatenate([R['mod'][v] for v in vv])
    pr.append(dict(animal=r, videos=len(vv), minutes=len(y) * DT / 60, accuracy=np.mean(y == p)))
pd.DataFrame(pr).to_csv(f'{OUT}/per_animal.csv', index=False)

# ---- ethograms: the two clips of the home page, plus clips chosen by rule (most of each behavior, median and worst agreement)
H = R['hum']; acc = {v: np.mean(R['mod'][v] == R['ref'][v]) for v in H}
share = lambda v, c: np.mean(H[v][0] == c)
pick = ['19oh4mincubdia13postclip3', '16ohhembrassensdia13postclip1']
for rule in [lambda v: share(v, 4), lambda v: share(v, 1), lambda v: share(v, 3), lambda v: share(v, 0)]:
    pick.append(max((v for v in H if v not in pick), key=rule))
srt = sorted(H, key=acc.get); pick.append(next(v for v in srt[len(srt) // 2:] if v not in pick)); pick.append(next(v for v in srt if v not in pick))
why = ['Example', 'Example', 'Most resting', 'Most grooming', 'Most rearing', 'Most locomotion', 'Typical agreement', 'Worst agreement']
eth = []
for n, (v, w) in enumerate(zip(pick, why), 1):
    a, s_, st = H[v]; sm = R['start'][v]; m = R['mod'][v]
    for track, seq, tt in (('Annotator 1', a, st), ('Annotator 2', s_, st), ('Model', m, sm)):
        for t, x in zip(tt, seq): eth.append(dict(clip=f'Clip {n}', why=w, agreement=acc[v], track=track, t=t / 30, behavior=EN[x]))
pd.DataFrame(eth).to_csv(f'{OUT}/ethograms.csv', index=False)

# ---- example frames: middle of the longest bout of each behavior, with tracked body points
def cl(n):
    n = unicodedata.normalize('NFC', n.lower()); n = re.sub(r"dlc.*", "", n)
    return n.replace(" ", "").replace("-", "").replace("_", "").replace("ó", "")
vid = {cl(os.path.splitext(os.path.basename(f))[0]): f for f in glob.glob(DATA + 'videos/*.mp4')}
pose = {cl(os.path.basename(f)): f for f in glob.glob(DATA + 'videos/*_filtered.csv')}
EDGES = [('Nose', 'Left_ear'), ('Nose', 'Right_ear'), ('Left_ear', 'Spine_1'), ('Right_ear', 'Spine_1'), ('Spine_1', 'Center'), ('Center', 'Spine_2'),
         ('Spine_2', 'Tail_base'), ('Left_fhip', 'Center'), ('Right_fhip', 'Center'), ('Left_bhip', 'Spine_2'), ('Right_bhip', 'Spine_2'),
         ('Tail_base', 'Tail_1'), ('Tail_1', 'Tail_2'), ('Tail_2', 'Tail_tip')]
fig, ax = plt.subplots(1, 5, figsize=(13, 2.9)); used = set(); h = 140
for c in range(5):
    cands = []
    for v in V:
        if v not in vid or v not in pose: continue
        y = R['ref'][v]; st = R['start'][v]; i = 0
        while i < len(y):
            j = i
            while j + 1 < len(y) and y[j + 1] == y[i] and st[j + 1] - st[j] <= 5: j += 1
            if y[i] == c: cands.append((j - i, v, st[(i + j) // 2] + 22))
            i = j + 1
    for _, v, fr in sorted(cands, reverse=True):          # longest bout with reliable tracking, from a video not used yet
        if v in used: continue
        P = pd.read_csv(pose[v], header=[0, 1, 2], index_col=0); P.columns = [f'{b}_{k}' for _, b, k in P.columns]; row = P.iloc[fr]
        if row[[k for k in P.columns if k.endswith('likelihood')]].min() > 0.95: break
    used.add(v)
    cap = cv2.VideoCapture(vid[v]); cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, img = cap.read(); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    pts = {b: (row[f'{b}_x'] + h, row[f'{b}_y'] + h) for b in dict.fromkeys(k.rsplit('_', 1)[0] for k in P.columns)}
    x0, y0 = int(pts['Center'][0] - h), int(pts['Center'][1] - h)
    ax[c].imshow(img[y0:y0 + 2 * h, x0:x0 + 2 * h], extent=(x0, x0 + 2 * h, y0 + 2 * h, y0))
    for a_, b_ in EDGES: ax[c].plot([pts[a_][0], pts[b_][0]], [pts[a_][1], pts[b_][1]], color='#f5c242', lw=1.2)
    ax[c].scatter([p[0] for p in pts.values()], [p[1] for p in pts.values()], s=9, color='#e8384f', zorder=3)
    ax[c].set_xlim(x0, x0 + 2 * h); ax[c].set_ylim(y0 + 2 * h, y0); ax[c].set_title(EN[c], fontsize=12, color='#333333'); ax[c].axis('off')
plt.tight_layout(); plt.savefig(f'{FIG}/behaviors.png', dpi=200, facecolor='white'); print('ok')
