"""Distance moved by the rat, in cm, from DeepLabCut output and a calibration made with calibrate.py.
The setup may have one calibration for all videos, or one per video (calibrate.py --per-video); videos without a
calibration in a per-video setup are skipped and listed.

Position = mean of the spine points (Spine_1, Center, Spine_2 by default), using only points with likelihood above 0.6,
gaps interpolated, smoothed with a 5-frame median. The path is measured at about 6 positions per second, so small
back-and-forth jitter of the tracking is not counted as movement.

When a video has both the raw and the filtered DeepLabCut CSV, only the filtered one is used.

Output: <out>_summary.csv (one row per video: duration, distance, distance per minute) and <out>_by_bin.csv (distance in
each bin, one minute by default).

Examples
  python distance.py dlc_csvs/ --calibration calibration.json --setup arena_A
  python distance.py video1DLC_filtered.csv video2DLC_filtered.csv --calibration calibration.json --setup arena_A --bin 30 --out run1
"""
import argparse,glob,json,os,warnings,numpy as np,pandas as pd,cv2

def positions(csv,points,lik):
    d=pd.read_csv(csv,header=[0,1,2]); g=lambda c:d.xs(c,axis=1,level=2).droplevel(0,axis=1).apply(pd.to_numeric,errors='coerce')
    X,Y,L=g('x'),g('y'),g('likelihood'); miss=[p for p in points if p not in X]
    if miss: raise SystemExit(f'{os.path.basename(csv)}: body points not found: {miss}. Available: {list(X.columns)}')
    ok=L[points]>lik
    with warnings.catch_warnings():   # frames where no point is reliable give NaN, filled in below
        warnings.simplefilter('ignore',RuntimeWarning); x=np.nanmean(np.where(ok,X[points],np.nan),1); y=np.nanmean(np.where(ok,Y[points],np.nan),1)
    sm=lambda a:pd.Series(a).interpolate().bfill().ffill().rolling(5,center=True,min_periods=1).median().values
    return sm(x),sm(y),float(np.mean(ok.any(axis=1)))

def to_cm(x,y,c):
    if c['mode']=='line': return x/c['px_per_cm'],y/c['px_per_cm']
    p=cv2.perspectiveTransform(np.float32(np.c_[x,y])[None],np.float32(c['homography']))[0]; return p[:,0],p[:,1]

def fps_of(csv,default):
    for v in (csv.split('DLC_')[0]+'.mp4',csv.split('DLC')[0]+'.mp4'):
        if os.path.exists(v):
            f=cv2.VideoCapture(v).get(cv2.CAP_PROP_FPS)
            if f and f>0: return f
    return default

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('inputs',nargs='+',help='DeepLabCut CSV files, or folders containing them')
    a.add_argument('--calibration',required=True); a.add_argument('--setup',required=True)
    a.add_argument('--bin',type=float,default=60,help='bin length in seconds (default 60)')
    a.add_argument('--fps',type=float,default=30,help='frame rate if the video is not found next to the CSV (default 30)')
    a.add_argument('--points',default='Spine_1,Center,Spine_2',help='body points averaged for the position')
    a.add_argument('--likelihood',type=float,default=0.6); a.add_argument('--out',default='distance')
    o=a.parse_args(); cal=json.load(open(o.calibration))
    if o.setup not in cal: raise SystemExit(f'Setup "{o.setup}" not in {o.calibration}. Available: {list(cal)}')
    c=cal[o.setup]; pts=o.points.split(',')
    def cal_of(name):   # one calibration for all videos, or the video's own one
        if not c.get('per_video'): return c
        return c['videos'].get(name)
    files=sorted({f for i in o.inputs for f in ([i] if os.path.isfile(i) else glob.glob(os.path.join(i,'*DLC*.csv'))) if f.endswith('.csv')})
    filt={f.split('DLC')[0] for f in files if f.endswith('_filtered.csv')}   # if a video has a filtered CSV, use only that one
    files=[f for f in files if f.endswith('_filtered.csv') or f.split('DLC')[0] not in filt]
    S=[]; Bn=[]
    for f in files:
        name=os.path.basename(f).split('DLC')[0]; cv_=cal_of(name)
        if cv_ is None: print(f'  {name}: no calibration for this video in setup "{o.setup}", skipped'); continue
        x,y,good=positions(f,pts,o.likelihood); fps=fps_of(f,o.fps); step=max(1,round(fps/6))
        xc,yc=to_cm(x,y,cv_); i=np.arange(0,len(xc),step); dd=np.r_[0,np.hypot(np.diff(xc[i]),np.diff(yc[i]))]; t=i/fps
        dur=len(xc)/fps
        S.append(dict(video=name,duration_s=round(dur,1),distance_cm=round(dd.sum(),1),cm_per_min=round(dd.sum()/dur*60,1),
                      frames_with_tracking=round(good,3),setup=o.setup,fps=fps))
        b=(t//o.bin).astype(int)
        for k in range(b.max()+1):
            Bn.append(dict(video=name,bin=k+1,start_s=k*o.bin,end_s=round(min((k+1)*o.bin,dur),1),distance_cm=round(dd[b==k].sum(),1)))
    pd.DataFrame(S).to_csv(o.out+'_summary.csv',index=False); pd.DataFrame(Bn).to_csv(o.out+'_by_bin.csv',index=False)
    print(f'{len(S)} videos -> {o.out}_summary.csv, {o.out}_by_bin.csv')

if __name__=='__main__': main()
