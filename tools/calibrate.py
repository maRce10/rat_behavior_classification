"""Calibrate pixel distances to centimetres.

Calibration can be set ONCE for all videos of a camera setup (default), or PER VIDEO (--per-video), when the camera
position or zoom changes between videos. distance.py uses whichever was saved under the setup name.

Two ways of marking a known distance:
  line  click the two ends of something of known length (for example one side of the arena) and give its length in cm.
  box   click the four corners of the arena floor, in order: top-left, top-right, bottom-right, bottom-left, and give the
        floor's width (top-left to top-right) and height (top-left to bottom-left) in cm. This also corrects for a camera
        that is not exactly above the arena (perspective), so it is the more accurate option.

Examples
  python calibrate.py video.mp4 --setup arena_A --mode box --width 60 --height 60          (once, for all videos)
  python calibrate.py videos/ --setup arena_B --per-video --mode line --length 60          (one calibration per video)
  python calibrate.py video.mp4 --setup arena_A --mode line --length 60 --points 55,240,800,240         (no window)
  python calibrate.py videos/ --setup arena_B --per-video --mode line --length 60 --points-file pts.csv (no window)
     pts.csv has columns video,points (points as "x1,y1,x2,y2,..."); optional columns length / width,height override
     the values given on the command line for that video.

In the window: left click adds a point, right click removes the last one, Enter saves. With --per-video also:
P reuses the previous video's points, S skips the video, Esc stops (calibrations done so far are kept).
A picture of each marked frame is saved next to the calibration file, for the record.
"""
import argparse,json,os,glob,datetime,numpy as np,pandas as pd,cv2

VEXT=('.mp4','.avi','.mov','.mkv','.MP4','.AVI','.MOV')
def read_frame(video,frame):
    cap=cv2.VideoCapture(video); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES,min(frame if frame is not None else n//2,max(n-1,0)))
    ok,img=cap.read()
    if not ok: raise SystemExit(f'Could not read a frame from {video}')
    return img

def draw(img,pts,mode,title=''):
    out=img.copy()
    for i,p in enumerate(pts):
        cv2.circle(out,tuple(int(v) for v in p),5,(0,255,255),-1); cv2.putText(out,str(i+1),(int(p[0])+6,int(p[1])-6),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    if len(pts)>1: cv2.polylines(out,[np.int32(pts)],mode=='box' and len(pts)==4,(0,255,255),2)
    if title: cv2.putText(out,title,(8,out.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
    return out

def click_points(img,mode,title,prev=None,per_video=False):
    """Returns the points, 'skip' or 'stop'."""
    need=2 if mode=='line' else 4; pts=[]
    keys='Enter = save'+(', P = previous points, S = skip, Esc = stop' if per_video else ', Esc = cancel')
    name='Calibration: '+('click the 2 ends of the known length' if mode=='line' else 'click the 4 floor corners: top-left, top-right, bottom-right, bottom-left')+' | '+keys
    def cb(ev,x,y,*_):
        if ev==cv2.EVENT_LBUTTONDOWN and len(pts)<need: pts.append((x,y))
        elif ev==cv2.EVENT_RBUTTONDOWN and pts: pts.pop()
    cv2.namedWindow(name,cv2.WINDOW_NORMAL); cv2.setMouseCallback(name,cb)
    try:
        while True:
            cv2.imshow(name,draw(img,pts,mode,title)); k=cv2.waitKey(30)&0xFF
            if k==27: return 'stop'
            if per_video and k in (ord('s'),ord('S')): return 'skip'
            if per_video and k in (ord('p'),ord('P')) and prev: pts[:]=[tuple(p) for p in prev]
            if k in (13,10) and len(pts)==need: return list(pts)
    finally: cv2.destroyAllWindows()

def make(pts,mode,length,width,height,img,video):
    h,w=img.shape[:2]; c=dict(mode=mode,points=[list(map(float,p)) for p in pts],frame_size=[w,h],video=os.path.basename(video),date=datetime.date.today().isoformat())
    if mode=='line':
        px=float(np.hypot(*np.subtract(pts[1],pts[0]))); c.update(length_cm=float(length),px_per_cm=px/float(length)); msg=f'{px:.1f} px = {length} cm -> {px/length:.3f} px per cm'
    else:
        width,height=float(width),float(height); H=cv2.getPerspectiveTransform(np.float32(pts),np.float32([[0,0],[width,0],[width,height],[0,height]])); c.update(width_cm=float(width),height_cm=float(height),homography=H.tolist())
        top=np.hypot(*np.subtract(pts[1],pts[0])); bot=np.hypot(*np.subtract(pts[2],pts[3])); lef=np.hypot(*np.subtract(pts[3],pts[0])); rig=np.hypot(*np.subtract(pts[2],pts[1]))
        msg=(f'px per cm: top {top/width:.3f}, bottom {bot/width:.3f}, left {lef/height:.3f}, right {rig/height:.3f}'
             +(' (sides differ by more than 5 %: the camera is tilted; box mode corrects for it)' if max(top,bot)/min(top,bot)>1.05 or max(lef,rig)/min(lef,rig)>1.05 else ''))
    return c,msg

def vname(v): return os.path.splitext(os.path.basename(v))[0]

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('videos',nargs='+',help='a video, or (with --per-video) videos and/or folders of videos')
    a.add_argument('--setup',required=True,help='name under which the calibration is saved; distance.py uses it')
    a.add_argument('--per-video',action='store_true',help='one calibration for each video instead of one for all')
    a.add_argument('--mode',choices=['line','box'],default='box'); a.add_argument('--length',type=float,help='line mode: length in cm')
    a.add_argument('--width',type=float,help='box mode: floor width in cm'); a.add_argument('--height',type=float,help='box mode: floor height in cm')
    a.add_argument('--points',help='x1,y1,x2,y2,... instead of clicking (single calibration)')
    a.add_argument('--points-file',help='CSV with columns video,points (and optionally length / width,height) instead of clicking (per video)')
    a.add_argument('--frame',type=int,help='frame to show (default: middle)')
    a.add_argument('--file',default='calibration.json',help='calibration file (default: calibration.json)')
    o=a.parse_args()
    if o.mode=='line' and not o.length and not o.points_file: a.error('line mode needs --length')
    if o.mode=='box' and not (o.width and o.height) and not o.points_file: a.error('box mode needs --width and --height')
    vids=[f for v in o.videos for f in ([v] if os.path.isfile(v) else sorted(glob.glob(os.path.join(v,'*')))) if f.endswith(VEXT)]
    if not vids: a.error('no videos found')
    if not o.per_video and len(vids)>1: a.error('several videos given: use --per-video, or give one video for a single calibration')
    need=2 if o.mode=='line' else 4; parse=lambda s:(lambda v:list(zip(v[::2],v[1::2])))([float(x) for x in str(s).split(',')])
    try: allc=json.load(open(o.file)) if os.path.exists(o.file) else {}
    except json.JSONDecodeError: raise SystemExit(f'{o.file} is not a valid calibration file; fix or remove it')
    picdir=os.path.splitext(o.file)[0]+'_pictures'; os.makedirs(picdir,exist_ok=True)
    def save():   # write to a temporary file first, so a failure never leaves a broken calibration file
        txt=json.dumps(allc,indent=1); tmp=o.file+'.tmp'; open(tmp,'w').write(txt); os.replace(tmp,o.file)
    if not o.per_video:
        img=read_frame(vids[0],o.frame); pts=parse(o.points) if o.points else click_points(img,o.mode,vname(vids[0]))
        if pts=='stop': raise SystemExit('Cancelled')
        if len(pts)!=need: a.error('wrong number of points for this mode')
        c,msg=make(pts,o.mode,o.length,o.width,o.height,img,vids[0]); c['per_video']=False; allc[o.setup]=c; save()
        cv2.imwrite(os.path.join(picdir,f'{o.setup}.png'),draw(img,pts,o.mode)); print(f'Setup "{o.setup}" (all videos) saved in {o.file}: {msg}')
        return
    tab=pd.read_csv(o.points_file).set_index('video') if o.points_file else None
    prev_setup=allc.get(o.setup,{}); per=prev_setup.get('videos',{}) if prev_setup.get('per_video') else {}
    allc[o.setup]=dict(per_video=True,mode=o.mode,videos=per); prev=None; done=skipped=0
    for i,v in enumerate(vids):
        k=vname(v); img=read_frame(v,o.frame); L,W,H=o.length,o.width,o.height
        if tab is not None:
            if k not in tab.index: print(f'  {k}: not in {o.points_file}, skipped'); skipped+=1; continue
            r=tab.loc[k]; pts=parse(r['points']); f_=lambda c,d:float(r[c]) if c in r and pd.notna(r[c]) else d; L=f_('length',L); W=f_('width',W); H=f_('height',H)
            if (o.mode=='line' and not L) or (o.mode=='box' and not (W and H)): print(f'  {k}: no length/size given, skipped'); skipped+=1; continue
        else:
            pts=click_points(img,o.mode,f'{i+1}/{len(vids)}  {k}',prev,True)
            if pts=='stop': print('Stopped; calibrations done so far are kept.'); break
            if pts=='skip': print(f'  {k}: skipped'); skipped+=1; continue
        if len(pts)!=need: print(f'  {k}: wrong number of points, skipped'); skipped+=1; continue
        c,msg=make(pts,o.mode,L,W,H,img,v); per[k]=c; prev=pts; done+=1; save()
        cv2.imwrite(os.path.join(picdir,f'{o.setup}__{k}.png'),draw(img,pts,o.mode)); print(f'  {k}: {msg}')
    print(f'Setup "{o.setup}" (per video) in {o.file}: {done} calibrated now, {skipped} skipped, {len(per)} in total.')

if __name__=='__main__': main()
