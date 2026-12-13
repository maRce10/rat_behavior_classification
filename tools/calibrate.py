"""Calibrate pixel distances to centimetres for one camera setup.

Two modes:
  line  click the two ends of something of known length (for example one side of the arena) and give its length in cm.
  box   click the four corners of the arena floor, in order: top-left, top-right, bottom-right, bottom-left, and give the
        floor's width (top-left to top-right) and height (top-left to bottom-left) in cm. This also corrects for a camera
        that is not exactly above the arena (perspective), so it is the more accurate option.

The calibration is saved under a setup name in a JSON file, so every video filmed with the same camera position can reuse it,
together with a picture of the frame with the marked points.

Examples
  python calibrate.py video.mp4 --setup arena_A --mode box --width 60 --height 60
  python calibrate.py video.mp4 --setup arena_A --mode line --length 60
  python calibrate.py video.mp4 --setup arena_A --mode box --width 60 --height 60 --points 120,40,730,38,735,455,118,460   (no window)

In the window: left click adds a point, right click removes the last one, Enter saves, Esc cancels.
"""
import argparse,json,os,datetime,numpy as np,cv2

def read_frame(video,frame):
    cap=cv2.VideoCapture(video); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES,min(frame if frame is not None else n//2,max(n-1,0)))
    ok,img=cap.read()
    if not ok: raise SystemExit(f'Could not read a frame from {video}')
    return img

def draw(img,pts,mode):
    out=img.copy()
    for i,p in enumerate(pts):
        cv2.circle(out,tuple(int(v) for v in p),5,(0,255,255),-1); cv2.putText(out,str(i+1),(int(p[0])+6,int(p[1])-6),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    if len(pts)>1: cv2.polylines(out,[np.int32(pts)],mode=='box' and len(pts)==4,(0,255,255),2)
    return out

def click_points(img,mode):
    need=2 if mode=='line' else 4; pts=[]; name='Calibration: '+('click the 2 ends of the known length' if mode=='line' else
        'click the 4 floor corners: top-left, top-right, bottom-right, bottom-left')+' | Enter = save, Esc = cancel'
    def cb(ev,x,y,*_):
        if ev==cv2.EVENT_LBUTTONDOWN and len(pts)<need: pts.append((x,y))
        elif ev==cv2.EVENT_RBUTTONDOWN and pts: pts.pop()
    cv2.namedWindow(name,cv2.WINDOW_NORMAL); cv2.setMouseCallback(name,cb)
    while True:
        cv2.imshow(name,draw(img,pts,mode)); k=cv2.waitKey(30)&0xFF
        if k==27: cv2.destroyAllWindows(); raise SystemExit('Cancelled')
        if k in (13,10) and len(pts)==need: break
    cv2.destroyAllWindows(); return pts

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('video'); a.add_argument('--setup',required=True,help='name of the camera setup, used by distance.py')
    a.add_argument('--mode',choices=['line','box'],default='box'); a.add_argument('--length',type=float,help='line mode: length in cm')
    a.add_argument('--width',type=float,help='box mode: floor width in cm'); a.add_argument('--height',type=float,help='box mode: floor height in cm')
    a.add_argument('--points',help='x1,y1,x2,y2,... instead of clicking'); a.add_argument('--frame',type=int,help='frame to show (default: middle)')
    a.add_argument('--file',default='calibration.json',help='calibration file (default: calibration.json)')
    o=a.parse_args()
    if o.mode=='line' and not o.length: a.error('line mode needs --length')
    if o.mode=='box' and not (o.width and o.height): a.error('box mode needs --width and --height')
    img=read_frame(o.video,o.frame); h,w=img.shape[:2]
    if o.points:
        v=[float(x) for x in o.points.split(',')]; pts=list(zip(v[::2],v[1::2]))
        if len(pts)!=(2 if o.mode=='line' else 4): a.error('wrong number of points for this mode')
    else: pts=click_points(img,o.mode)
    c=dict(mode=o.mode,points=[list(map(float,p)) for p in pts],frame_size=[w,h],video=os.path.basename(o.video),date=datetime.date.today().isoformat())
    if o.mode=='line':
        px=float(np.hypot(*np.subtract(pts[1],pts[0]))); c.update(length_cm=o.length,px_per_cm=px/o.length)
        msg=f'{px:.1f} px = {o.length} cm -> {px/o.length:.3f} px per cm'
    else:
        H=cv2.getPerspectiveTransform(np.float32(pts),np.float32([[0,0],[o.width,0],[o.width,o.height],[0,o.height]]))
        c.update(width_cm=o.width,height_cm=o.height,homography=H.tolist())
        top=np.hypot(*np.subtract(pts[1],pts[0])); bot=np.hypot(*np.subtract(pts[2],pts[3])); lef=np.hypot(*np.subtract(pts[3],pts[0])); rig=np.hypot(*np.subtract(pts[2],pts[1]))
        msg=(f'px per cm: top {top/o.width:.3f}, bottom {bot/o.width:.3f}, left {lef/o.height:.3f}, right {rig/o.height:.3f}'
             +('  (sides differ by more than 5 %: the camera is tilted, the box mode corrects for it)' if max(top,bot)/min(top,bot)>1.05 or max(lef,rig)/min(lef,rig)>1.05 else ''))
    allc=json.load(open(o.file)) if os.path.exists(o.file) else {}
    allc[o.setup]=c; json.dump(allc,open(o.file,'w'),indent=1)
    pic=os.path.splitext(o.file)[0]+f'_{o.setup}.png'; cv2.imwrite(pic,draw(img,pts,o.mode))
    print(f'Setup "{o.setup}" saved in {o.file} ({msg}); picture: {pic}')

if __name__=='__main__': main()
