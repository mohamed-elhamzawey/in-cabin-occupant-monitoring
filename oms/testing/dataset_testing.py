"""
╔══════════════════════════════════════════════════════════════════════════╗
║   POSTURE (YOLO11) + WEIGHT (MediaPipe) — STILL-GATED BASELINE         ║
╠══════════════════════════════════════════════════════════════════════════╣
║   • Posture: YOLO11-pose (UPRIGHT/LEAN L/R/FWD/MOVING/NO PERSON)       ║
║   • Weight:  MediaPipe Pose keypoints → elliptic-cylinder volume       ║
║   • Baseline weight collected ONLY while person SITS STILL + UPRIGHT   ║
║   • Excel: Keypoints / Distances (+Posture,+Still) / Events sheets     ║
║   • Panel: NO gender, NO height — just kg, lbs, volume, segments       ║
╠══════════════════════════════════════════════════════════════════════════╣
║   F=Full P=Pause R=Reweigh W=Density S=Shot Q=Quit                     ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
import sys,time,os,urllib.request,math,collections
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision as mpv
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════
#  CONFIG — edit these
# ══════════════════════════════════════════════════════════
VIDEO_PATH   = "path/to/video.mp4"
LOOP_VIDEO   = True
SCREEN_W,SCREEN_H = 1920,1080
WINDOW_NAME  = "Driver Monitor - Posture + Weight"

WEIGHT_DENSITY   = 1.40    # ↑ low weight / ↓ high weight
WEIGHT_MIN,WEIGHT_MAX = 45.0, 200.0
BASELINE_SAMPLES = 40
BASELINE_TRIM    = 0.15

STILL_PX_THRESH  = 4.0     # avg keypoint motion (px)
STILL_MIN_FRAMES = 12      # consecutive still frames

LEAN_SIDE_DEG    = 12.0
LEAN_FWD_RATIO   = 0.32
YOLO_KP_CONF     = 0.35

# ── Posture alerts ────────────────────────────────────────
# Alert fires when a non-UPRIGHT posture lasts for ALERT_HOLD_FRAMES.
# After alert fires, cooldown prevents spam for ALERT_COOLDOWN_S seconds.
ALERT_HOLD_FRAMES = 25     # ~1 sec at 25fps before alert triggers
ALERT_COOLDOWN_S  = 5.0    # seconds between repeated alerts

EXCEL_DIR   = "excel_output"
EXCEL_ON    = True
LOG_EVERY_N = 5

# ══════════════════════════════════════════════════════════
#  WINDOW (fullscreen before model load)
# ══════════════════════════════════════════════════════════
cv2.namedWindow(WINDOW_NAME,cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)
_b=np.zeros((SCREEN_H,SCREEN_W,3),np.uint8)
cv2.putText(_b,"Loading models...",(SCREEN_W//2-200,SCREEN_H//2),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,255,180),2)
cv2.imshow(WINDOW_NAME,_b); cv2.waitKey(1)
is_fs=True

# ══════════════════════════════════════════════════════════
#  LANDMARK INDICES
# ══════════════════════════════════════════════════════════
# MediaPipe (weight)
P_NOSE=0;P_LEAR=7;P_REAR=8;P_LSHO=11;P_RSHO=12;P_LELB=13;P_RELB=14
P_LWRI=15;P_RWRI=16;P_LHIP=23;P_RHIP=24;P_LKNE=25;P_RKNE=26;P_LANK=27;P_RANK=28
VIS=0.35
# YOLO (posture)
Y_NOSE=0;Y_LSHO=5;Y_RSHO=6
# body-model
REF_SHO=39.5; REF_HD=23.0; TDR=0.66; ADR=0.78; LDR=0.74
MP_PAIRS=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(0,11),(0,12)]

# ══════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════
PM="pose_landmarker_full.task"
PU="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
if not os.path.exists(PM): print(f"[DL] {PM}..."); urllib.request.urlretrieve(PU,PM)
pose_lm=mpv.PoseLandmarker.create_from_options(mpv.PoseLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=PM),
    running_mode=mpv.RunningMode.IMAGE,num_poses=1,
    min_pose_detection_confidence=0.6,min_pose_presence_confidence=0.6,min_tracking_confidence=0.6))
print("[OK] MediaPipe Pose (weight)")
print("[INFO] Loading YOLO11-pose...")
yolo=YOLO("yolo11n-pose.pt")
print("[OK] YOLO11-pose (posture)")

# ══════════════════════════════════════════════════════════
#  VIDEO
# ══════════════════════════════════════════════════════════
if not os.path.exists(VIDEO_PATH): print(f"[ERR] Not found: {VIDEO_PATH}"); sys.exit(1)
cap=cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened(): print(f"[ERR] Can't open: {VIDEO_PATH}"); sys.exit(1)
vfps=cap.get(cv2.CAP_PROP_FPS); totf=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fdel=max(1,int(1000/vfps)) if vfps>0 else 33
print(f"[OK] {os.path.basename(VIDEO_PATH)} {vfps:.0f}fps {totf}fr")

# ══════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════
def ed(a,b): return math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2)
def ecL(r1,r2,h): return math.pi*r1*r2*h/1000.0
def spL(r): return (4/3)*math.pi*r**3/1000.0

# ══════════════════════════════════════════════════════════
#  STILLNESS DETECTOR
#  Tracks frame-to-frame motion of 5 core MediaPipe joints.
#  Returns True only after STILL_MIN_FRAMES consecutive
#  low-motion frames (avg displacement ≤ STILL_PX_THRESH).
# ══════════════════════════════════════════════════════════
class StillDet:
    TRK=[P_NOSE,P_LSHO,P_RSHO,P_LHIP,P_RHIP]
    def __init__(s): s.prev=None; s.run=0; s.mpx=0.0
    def update(s,pl,w,h):
        if pl is None: s.prev=None; s.run=0; s.mpx=0.0; return False
        pts={}
        for i in s.TRK:
            lm=pl[i]; v=getattr(lm,"visibility",getattr(lm,"presence",1.0))
            if v>=VIS: pts[i]=(lm.x*w,lm.y*h)
        if s.prev is None or len(pts)<3: s.prev=pts; s.run=0; return False
        cm=[i for i in pts if i in s.prev]
        if not cm: s.prev=pts; s.run=0; return False
        s.mpx=sum(ed(pts[i],s.prev[i]) for i in cm)/len(cm)
        s.prev=pts
        s.run = s.run+1 if s.mpx<=STILL_PX_THRESH else 0
        return s.run>=STILL_MIN_FRAMES
    @property
    def prog(s): return min(1.0,s.run/max(STILL_MIN_FRAMES,1))

still=StillDet()

# ══════════════════════════════════════════════════════════
#  YOLO11 POSTURE CLASSIFIER
#  Reads shoulder-line tilt and nose position from YOLO11
#  keypoints. Combined with stillness to classify posture:
#    UPRIGHT / LEAN LEFT / LEAN RIGHT / LEAN FORWARD / MOVING
# ══════════════════════════════════════════════════════════
class PostureCls:
    def __init__(s,sm=8): s.h=collections.deque(maxlen=sm)
    def classify(s,ykp,st):
        if ykp is None: s.h.append("NO PERSON"); return s._v(),0.0
        def g(i):
            x,y,c=ykp[i]; return (float(x),float(y)) if c>=YOLO_KP_CONF else None
        ls,rs,ns=g(Y_LSHO),g(Y_RSHO),g(Y_NOSE)
        if not(ls and rs): s.h.append("NO PERSON"); return s._v(),0.0
        dx=rs[0]-ls[0]; dy=rs[1]-ls[1]; ang=math.degrees(math.atan2(dy,dx))
        if ang>90: ang-=180
        if ang<-90: ang+=180
        sw=ed(ls,rs); ms=((ls[0]+rs[0])/2,(ls[1]+rs[1])/2)
        lb="UPRIGHT"
        if not st: lb="MOVING"
        elif ang<=-LEAN_SIDE_DEG: lb="LEAN LEFT"
        elif ang>=LEAN_SIDE_DEG: lb="LEAN RIGHT"
        elif ns and sw>1:
            if (ns[1]-ms[1])/sw > -LEAN_FWD_RATIO: lb="LEAN FORWARD"
        s.h.append(lb); return s._v(),ang
    def _v(s):
        if not s.h: return "NO PERSON"
        return max(set(s.h),key=list(s.h).count)

pcls=PostureCls()

# ══════════════════════════════════════════════════════════
#  POSTURE ALERT TRACKER
#  Fires an alert when LEAN LEFT/RIGHT/FORWARD is sustained
#  for ALERT_HOLD_FRAMES. Tracks duration for Excel logging.
# ══════════════════════════════════════════════════════════
class PostureAlert:
    ALERTABLE = {"LEAN LEFT","LEAN RIGHT","LEAN FORWARD"}

    def __init__(s):
        s.cur_post   = "UPRIGHT"      # current confirmed posture
        s.hold_count = 0              # frames in current non-upright posture
        s.alert_active = False        # True while alert banner is showing
        s.alert_type   = ""           # which lean triggered the alert
        s.alert_start_frame = 0       # frame when alert started
        s.alert_start_time  = 0.0     # time when alert started
        s.last_alert_time   = 0.0     # for cooldown
        s.duration_s = 0.0            # how long current alert has been active

    def update(s, posture, frame_no, t_s):
        """
        Returns dict:
          fired   : True on the frame the alert first triggers
          active  : True while alert banner should show
          type    : alert posture label
          dur_s   : seconds the alert has been active
          cleared : True on the frame the alert clears (back to UPRIGHT)
        """
        result = {"fired":False, "active":False, "type":"",
                  "dur_s":0.0, "cleared":False}

        if posture in s.ALERTABLE:
            if posture == s.cur_post:
                s.hold_count += 1
            else:
                s.cur_post = posture
                s.hold_count = 1

            # Fire alert after sustained hold
            if s.hold_count >= ALERT_HOLD_FRAMES and not s.alert_active:
                if t_s - s.last_alert_time >= ALERT_COOLDOWN_S:
                    s.alert_active = True
                    s.alert_type = posture
                    s.alert_start_frame = frame_no
                    s.alert_start_time = t_s
                    s.last_alert_time = t_s
                    result["fired"] = True

            if s.alert_active:
                s.duration_s = t_s - s.alert_start_time
                result["active"] = True
                result["type"] = s.alert_type
                result["dur_s"] = s.duration_s

        else:
            # Posture back to UPRIGHT/MOVING/NO PERSON
            if s.alert_active:
                result["cleared"] = True
                result["type"] = s.alert_type
                result["dur_s"] = s.duration_s
            s.cur_post = posture
            s.hold_count = 0
            s.alert_active = False
            s.alert_type = ""
            s.duration_s = 0.0

        return result

palert = PostureAlert()

def yolo_posture(frame,st):
    res=yolo(frame,verbose=False,conf=0.4); ykp=None; bb=None
    for r in res:
        if r.keypoints is not None and len(r.keypoints.data)>0:
            ykp=r.keypoints.data[0].cpu().numpy()
        if r.boxes is not None and len(r.boxes)>0:
            bb=tuple(int(v) for v in r.boxes.xyxy[0].cpu().numpy())
        break
    post,ang=pcls.classify(ykp,st)
    return post,ang,bb,ykp

# ══════════════════════════════════════════════════════════
#  BASELINE WEIGHT ESTIMATOR
#  Collects raw weight samples ONLY from good still frames,
#  then locks to their trimmed average once enough arrive.
# ══════════════════════════════════════════════════════════
class BaseWE:
    def __init__(s,n=BASELINE_SAMPLES,t=BASELINE_TRIM):
        s.n=n; s.t=t; s.samp=[]; s.lk=None; s._lv=None
    @property
    def locked(s): return s.lk is not None
    @property
    def prog(s): return min(1.0,len(s.samp)/max(s.n,1))
    def reset(s): s.samp=[]; s.lk=None; s._lv=None
    def _tm(s):
        v=sorted(s.samp); k=int(len(v)*s.t)
        c=v[k:len(v)-k] if len(v)-2*k>=1 else v
        return sum(c)/len(c)
    def update(s,raw,good):
        if s.lk is not None: return s.lk
        s._lv = raw if s._lv is None else 0.85*s._lv+0.15*raw
        if good:
            s.samp.append(raw)
            if len(s.samp)>=s.n:
                s.lk=s._tm()
                print(f"[WEIGHT] LOCKED {s.lk:.1f} kg ({len(s.samp)} still-frames)")
                return s.lk
        return s._lv

west=BaseWE()

# ══════════════════════════════════════════════════════════
#  WEIGHT ESTIMATION (MediaPipe keypoints — NOT YOLO)
#  Baseline sample accepted ONLY when:
#    is_still AND posture=="UPRIGHT" AND both hips AND conf≥0.70
# ══════════════════════════════════════════════════════════
def est_weight(pl,w,h,is_still,posture):
    if pl is None: return None
    def P(i):
        lm=pl[i]; v=getattr(lm,"visibility",getattr(lm,"presence",1.0))
        return (lm.x*w,lm.y*h) if v>=VIS else None
    nose=P(P_NOSE); lsho=P(P_LSHO); rsho=P(P_RSHO)
    lelb=P(P_LELB); relb=P(P_RELB); lwri=P(P_LWRI); rwri=P(P_RWRI)
    lhip=P(P_LHIP); rhip=P(P_RHIP); lkne=P(P_LKNE); rkne=P(P_RKNE)
    lank=P(P_LANK); rank=P(P_RANK); lear=P(P_LEAR); rear=P(P_REAR)
    if not(lsho and rsho): return None
    conf=1.0; sw=ed(lsho,rsho)
    if lhip and rhip: hw=ed(lhip,rhip)
    else: hw=sw*0.82; conf-=0.12
    ms=((lsho[0]+rsho[0])/2,(lsho[1]+rsho[1])/2)
    if lhip and rhip:
        mh=((lhip[0]+rhip[0])/2,(lhip[1]+rhip[1])/2); tp=ed(ms,mh)
    else: tp=sw*1.40; conf-=0.10
    if lear and rear: hp=ed(lear,rear)/0.70
    else: hp=sw*0.55; conf-=0.10
    def av(a,b,fb):
        v=[x for x in(a,b) if x is not None]; return sum(v)/len(v) if v else fb
    ua=av(ed(lsho,lelb) if lelb else None,ed(rsho,relb) if relb else None,sw*0.70)
    fa=av(ed(lelb,lwri) if(lelb and lwri) else None,ed(relb,rwri) if(relb and rwri) else None,sw*0.58)
    ul=av(ed(lhip,lkne) if(lhip and lkne) else None,ed(rhip,rkne) if(rhip and rkne) else None,sw*1.0)
    ll=av(ed(lkne,lank) if(lkne and lank) else None,ed(rkne,rank) if(rkne and rank) else None,sw*0.95)
    ss=REF_SHO/max(sw,1); sh=REF_HD/max(hp,1)
    hok=(0.05<sh<0.55) and hp>20
    sc=0.4*ss+0.6*sh if hok else ss
    def cl(v,lo,hi): return max(lo,min(hi,v))
    swc=cl(sw*sc,24,58); hwc=cl(hw*sc,18,65); tpc=cl(tp*sc,28,82)
    uac=cl(ua*sc,18,52); fac=cl(fa*sc,14,42); ulc=cl(ul*sc,22,62); llc=cl(ll*sc,18,56)
    vh=spL(REF_HD/2); r1=swc/2

    # ── HIP-WIDTH FLOOR CLAMP ─────────────────────────────────────────────
    # In dark IR / cabin cameras the hips are often poorly detected
    # (occluded by steering wheel / seatbelt), giving unrealistically
    # small hip_cm values like 23 cm. This makes leg volume (and total
    # weight) far too low — especially for larger people.
    #
    # Fix: a real adult's hips are NEVER narrower than ~72% of their
    # shoulder width. Clamp hip_cm to this anatomical minimum.
    hwc = max(hwc, swc * 0.72)

    vt=ecL(r1, r1*TDR, tpc)
    ra=3.5; va=2*(ecL(ra,ra*ADR,uac)+ecL(ra*0.85,ra*0.85*ADR,fac))
    rt=hwc/4; rl=rt*0.70; vl=2*(ecL(rt,rt*LDR,ulc)+ecL(rl,rl*LDR,llc))
    vtot=vh+vt+va+vl
    raw=float(np.clip(vtot*WEIGHT_DENSITY,WEIGHT_MIN,WEIGHT_MAX))
    fc=float(np.clip(conf,0.3,1.0))
    good=(is_still and posture=="UPRIGHT" and lhip is not None and rhip is not None and fc>=0.70)
    wkg=west.update(raw,good)
    return {"weight_kg":wkg,"weight_lo":wkg*0.96,"weight_hi":wkg*1.04,
        "volume_L":vtot,"scale":sc,"shoulder_cm":swc,"hip_cm":hwc,"conf":fc,
        "locked":west.locked,"lock_prog":west.prog,"sampling":good,
        "seg":{"Head":vh,"Torso":vt,"Arms":va,"Legs":vl},
        "torso_cm":tpc,"ua_cm":uac,"fa_cm":fac,"ul_cm":ulc,"ll_cm":llc}

# ══════════════════════════════════════════════════════════
#  EXCEL LOGGER — 3 sheets
# ══════════════════════════════════════════════════════════
class XLog:
    MP_KP=[("nose",P_NOSE),("l_ear",P_LEAR),("r_ear",P_REAR),
        ("l_sho",P_LSHO),("r_sho",P_RSHO),("l_elb",P_LELB),("r_elb",P_RELB),
        ("l_wri",P_LWRI),("r_wri",P_RWRI),("l_hip",P_LHIP),("r_hip",P_RHIP),
        ("l_kne",P_LKNE),("r_kne",P_RKNE),("l_ank",P_LANK),("r_ank",P_RANK)]
    YL_KP=[("y_nose",0),("y_leye",1),("y_reye",2),("y_lear",3),("y_rear",4),
        ("y_lsho",5),("y_rsho",6),("y_lelb",7),("y_relb",8),
        ("y_lwri",9),("y_rwri",10),("y_lhip",11),("y_rhip",12),
        ("y_lkne",13),("y_rkne",14),("y_lank",15),("y_rank",16)]
    def __init__(s,d):
        s.ok=False
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font,PatternFill,Alignment
            s._F=Font;s._P=PatternFill;s._A=Alignment
        except: print("[EXCEL] pip install openpyxl"); return
        os.makedirs(d,exist_ok=True)
        s.path=os.path.join(d,f"log_{time.strftime('%Y%m%d_%H%M%S')}.xlsx")
        s.wb=Workbook()
        s.w1=s.wb.active; s.w1.title="Keypoints"
        h=["Frame","Time_s"]
        for n,_ in s.MP_KP: h+=[f"mp_{n}_x",f"mp_{n}_y",f"mp_{n}_vis"]
        for n,_ in s.YL_KP: h+=[f"{n}_x",f"{n}_y",f"{n}_conf"]
        h+=["Posture","Still"]
        s.w1.append(h)
        s.w2=s.wb.create_sheet("Distances")
        s.w2.append(["Frame","Time_s","Shoulder_px","Shoulder_cm","Torso_px","Torso_cm",
            "Hip_px","Hip_cm","UpperArm_px","UpperArm_cm","Forearm_px","Forearm_cm",
            "UpperLeg_px","UpperLeg_cm","LowerLeg_px","LowerLeg_cm",
            "Scale","Weight_kg","Volume_L","Locked","Posture","Still","Motion_px"])
        s.w3=s.wb.create_sheet("Alerts")
        s.w3.append(["Frame","Time_s","Alert_Type","Detail","Duration_s","Posture","Weight_kg","Sho_angle"])
        bd=s._F(bold=True,color="FFFFFF",name="Arial",size=10)
        fl=s._P("solid",start_color="2E5A88")
        al=s._A(horizontal="center")
        for ws in(s.w1,s.w2,s.w3):
            for c in ws[1]: c.font=bd;c.fill=fl;c.alignment=al
            ws.freeze_panes="A2"
        s._n=0;s._wl=False;s._lp="UPRIGHT";s.ok=True
        print(f"[EXCEL] {s.path}")
    def log(s,fn,ts,pl,w,h,wd,post,st,ykp,ang,mpx,ai):
        if not s.ok: return
        def mkp(i):
            if pl is None or i>=len(pl): return("","","")
            lm=pl[i];v=getattr(lm,"visibility",getattr(lm,"presence",1.0))
            return(round(lm.x*w,1),round(lm.y*h,1),round(v,3))
        def ykv(idx):
            if ykp is None or idx>=len(ykp): return("","","")
            x,y,c=ykp[idx]; return(round(float(x),1),round(float(y),1),round(float(c),3))
        r=[fn,round(ts,2)]
        for _,i in s.MP_KP: r+=list(mkp(i))
        for _,i in s.YL_KP: r+=list(ykv(i))
        r+=[post,"YES" if st else "no"]
        s.w1.append(r)
        if wd:
            sc=wd["scale"]
            def pc(cm): return(round(cm/sc,1) if sc>0 else 0,round(cm,1))
            a=pc(wd["shoulder_cm"]);b=pc(wd["torso_cm"]);c=pc(wd["hip_cm"])
            d=pc(wd["ua_cm"]);e=pc(wd["fa_cm"]);f=pc(wd["ul_cm"]);g=pc(wd["ll_cm"])
            s.w2.append([fn,round(ts,2),*a,*b,*c,*d,*e,*f,*g,
                round(sc,5),round(wd["weight_kg"],1),round(wd["volume_L"],1),
                "YES" if wd.get("locked") else "no",post,"YES" if st else "no",round(mpx,2)])
            if wd.get("locked") and not s._wl:
                s.w3.append([fn,round(ts,2),"BASELINE_LOCKED","Weight locked","",post,round(wd["weight_kg"],1),""])
            s._wl=wd.get("locked",False)
        if post!=s._lp and post!="NO PERSON":
            s.w3.append([fn,round(ts,2),"POSTURE_CHANGE",f"{s._lp}->{post}","",post,"",round(ang,1)])
            s._lp=post
        if ai.get("fired"):
            wk=round(wd["weight_kg"],1) if wd else ""
            s.w3.append([fn,round(ts,2),"POSTURE_ALERT_START",ai["type"],"",ai["type"],wk,round(ang,1)])
        if ai.get("cleared"):
            s.w3.append([fn,round(ts,2),"POSTURE_ALERT_END",ai["type"],round(ai["dur_s"],1),post,"",round(ang,1)])
        s._n+=1
        if s._n>=200: s.flush();s._n=0
    def ev(s,fn,ts,e,d="",w=None):
        if s.ok: s.w3.append([fn,round(ts,2),e,d,"","",round(w,1) if w else "",""])
    def flush(s):
        if not s.ok: return
        try: s.wb.save(s.path)
        except PermissionError: print("[EXCEL] Close file in Excel first")
        except Exception as e: print(f"[EXCEL] {e}")
    def close(s):
        if not s.ok: return
        for ws in(s.w1,s.w2,s.w3):
            for col in ws.columns:
                wt=max((len(str(c.value)) for c in col if c.value is not None),default=8)
                ws.column_dimensions[col[0].column_letter].width=min(wt+2,18)
        s.flush(); print(f"[EXCEL] Saved {s.path}")

# ══════════════════════════════════════════════════════════
#  DRAWING
# ══════════════════════════════════════════════════════════
def put(f,t,p,c,s=0.38,th=1):
    cv2.putText(f,t,p,cv2.FONT_HERSHEY_SIMPLEX,s,c,th,cv2.LINE_AA)
def pnl(f,x1,y1,x2,y2,col=(15,15,15),a=0.45):
    o=f.copy();cv2.rectangle(o,(x1,y1),(x2,y2),col,-1);cv2.addWeighted(o,a,f,1-a,0,f)

PC={"UPRIGHT":(30,220,90),"LEAN LEFT":(50,80,255),"LEAN RIGHT":(255,100,30),
    "LEAN FORWARD":(0,160,255),"MOVING":(0,210,230),"NO PERSON":(120,120,120)}

def d_skel(f,pl,w,h,lk):
    c=(80,200,120) if lk else (220,160,60)
    def g(i):
        lm=pl[i];v=getattr(lm,"visibility",getattr(lm,"presence",1.0))
        return(int(lm.x*w),int(lm.y*h)) if v>=VIS else None
    for a,b in MP_PAIRS:
        pa,pb=g(a),g(b)
        if pa and pb: cv2.line(f,pa,pb,c,1,cv2.LINE_AA)
    for i in[P_NOSE,P_LSHO,P_RSHO,P_LHIP,P_RHIP,P_LKNE,P_RKNE]:
        p=g(i)
        if p: cv2.circle(f,p,4,c,-1);cv2.circle(f,p,4,(255,255,255),1)

def d_ybox(f,bb,post):
    if not bb: return
    c=PC.get(post,(150,150,150)); cv2.rectangle(f,bb[:2],bb[2:],c,1,cv2.LINE_AA)
    put(f,post,(bb[0]+3,max(12,bb[1]-6)),c,0.42,1)

def d_meas(f,pl,w,h,wd):
    if not wd: return
    def g(i):
        lm=pl[i];v=getattr(lm,"visibility",getattr(lm,"presence",1.0))
        return(int(lm.x*w),int(lm.y*h)) if v>=VIS else None
    ls,rs=g(P_LSHO),g(P_RSHO); lh,rh=g(P_LHIP),g(P_RHIP)
    def dl(p1,p2,c,lb):
        if not(p1 and p2): return
        cv2.line(f,p1,p2,c,1,cv2.LINE_AA)
        put(f,lb,((p1[0]+p2[0])//2+4,(p1[1]+p2[1])//2-5),c,0.35,1)
    dl(ls,rs,(60,60,230),f"SW={wd['shoulder_cm']:.1f}cm")
    dl(lh,rh,(50,210,240),f"HW={wd['hip_cm']:.1f}cm")

def d_posture(f,post,st,mpx,sp,w,h):
    c=PC.get(post,(150,150,150))
    pnl(f,8,8,215,105,a=0.4)
    put(f,"POSTURE (YOLO11)",(14,24),(0,220,140),0.38,1)
    put(f,post,(14,47),c,0.55,2)
    sc=(30,220,90) if st else (0,160,255)
    put(f,"SITTING STILL" if st else "MOVING",(14,68),sc,0.4,1)
    put(f,f"motion:{mpx:.1f}px  still:{int(sp*100)}%",(14,84),(150,150,150),0.34,1)
    cv2.rectangle(f,(14,92),(194,98),(40,45,60),-1)
    cv2.rectangle(f,(14,92),(14+int(sp*180),98),sc,-1)

def d_alert_banner(f,ai,w,h):
    """Bottom alert banner for posture warnings."""
    if not ai.get("active"): return
    typ=ai["type"]; dur=ai["dur_s"]
    acol=PC.get(typ,(0,100,200))
    pnl(f,0,h-58,w,h-26,col=acol,a=0.7)
    put(f,f"!! POSTURE ALERT: {typ}  ({dur:.1f}s) — Sit straight !!",(w//2-260,h-36),(255,255,255),0.55,2)

def d_weight(f,wd,w,h):
    if not wd:
        pnl(f,w-178,10,w-10,55,col=(30,20,20),a=0.5)
        put(f,"NO POSE",(w-170,35),(0,120,255),0.4,1); return
    PW,PH=168,168; x1=w-PW-10; y1=10; x2=x1+PW
    lk=wd.get("locked",False); sa=wd.get("sampling",False)
    pnl(f,x1,y1,x2,y1+PH,col=(20,20,28),a=0.45)
    bc=(70,170,90) if lk else (40,160,220)
    cv2.rectangle(f,(x1,y1),(x2,y1+20),bc,-1)
    put(f,"WEIGHT (LOCKED)" if lk else "WEIGHT (MEASURING)",(x1+6,y1+14),(0,0,0),0.36,1)
    wc=(80,230,120) if lk else (140,200,160)
    put(f,f"{wd['weight_kg']:.1f}",(x1+6,y1+50),wc,0.95,2)
    put(f,"kg",(x1+95,y1+50),(150,150,150),0.45,1)
    put(f,f"{wd['weight_kg']*2.205:.0f} lb | {wd['weight_lo']:.0f}-{wd['weight_hi']:.0f}",
        (x1+6,y1+66),(150,150,150),0.34,1)
    cv2.line(f,(x1+6,y1+74),(x2-6,y1+74),(60,60,70),1)
    if lk:
        put(f,f"Vol : {wd['volume_L']:.1f} L",(x1+6,y1+90),(200,200,210),0.36,1)
        put(f,f"Sho : {wd['shoulder_cm']:.1f} cm",(x1+6,y1+105),(200,200,210),0.36,1)
        sg=list(wd["seg"].items()); mx=max(v for _,v in sg)
        for i,(n,v) in enumerate(sg):
            by=y1+120+i*9; bw=int((v/max(mx,1))*60)
            put(f,n[0],(x1+6,by+5),(140,140,150),0.30,1)
            cv2.rectangle(f,(x1+16,by),(x1+16+bw,by+5),(90,170,230),-1)
    else:
        pr=wd.get("lock_prog",0)
        put(f,"Collecting (still)..." if sa else "Waiting: sit still",
            (x1+6,y1+90),(80,220,140) if sa else (0,170,255),0.32,1)
        bx,by,bw=x1+6,y1+102,PW-12
        cv2.rectangle(f,(bx,by),(bx+bw,by+10),(40,45,60),-1)
        cv2.rectangle(f,(bx,by),(bx+int(pr*bw),by+10),(40,180,220),-1)
        cv2.rectangle(f,(bx,by),(bx+bw,by+10),(90,100,120),1)
        put(f,f"Baseline: {int(pr*100)}%",(x1+6,y1+128),(160,180,200),0.34,1)
        put(f,f"({len(west.samp)}/{BASELINE_SAMPLES} still-frames)",
            (x1+6,y1+143),(120,130,150),0.30,1)
        put(f,"R = re-measure",(x1+6,y1+158),(120,130,150),0.30,1)

def d_hud(f,fps,pau,w,h):
    pnl(f,0,h-24,w,h,col=(12,15,24),a=0.8)
    put(f,f"FPS:{fps:.0f}  D:{WEIGHT_DENSITY:.2f}   "
        f"F=Full P=Pause R=Reweigh W=Density S=Shot Q=Quit"
        f"{'  [PAUSED]' if pau else ''}",(10,h-8),(120,120,130),0.35,1)

def d_prog(f,cf,tf,w,h):
    p=cf/max(tf,1)
    cv2.rectangle(f,(10,h-30),(w-10,h-26),(50,50,50),-1)
    cv2.rectangle(f,(10,h-30),(10+int(p*(w-20)),h-26),(80,180,80),-1)

# ══════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════
pau=False; cf=0; prev=time.time(); fps=0.0; _sn=0
DP=[1.10,1.20,1.28,1.36,1.45,1.55,1.65]; _di=DP.index(1.28)
xl=XLog(EXCEL_DIR) if EXCEL_ON else None
os.makedirs("screenshots",exist_ok=True)
print("[READY]")

while True:
    if pau:
        k=cv2.waitKey(30)&0xFF
        if k in(ord('p'),ord('P')): pau=False
        elif k in(ord('q'),ord('Q'),27): break
        elif k in(ord('f'),ord('F')):
            is_fs=not is_fs
            cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if is_fs else cv2.WINDOW_NORMAL)
        continue

    ret,frame=cap.read(); cf+=1
    if not ret:
        if LOOP_VIDEO: cap.set(cv2.CAP_PROP_POS_FRAMES,0);cf=0;continue
        else: break

    now=time.time(); fps=0.9*fps+0.1/(max(now-prev,1e-9)); prev=now
    h,w=frame.shape[:2]

    # 1) MediaPipe Pose → weight keypoints
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    mpi=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
    pr=pose_lm.detect(mpi)
    pl=pr.pose_landmarks[0] if pr.pose_landmarks else None

    # 2) Stillness (MediaPipe keypoint motion)
    is_st=still.update(pl,w,h)

    # 3) YOLO11 → posture identification
    post,ang,ybb,ykp=yolo_posture(frame,is_st)

    # 4) Weight (MediaPipe only, still-gated baseline)
    wd=est_weight(pl,w,h,is_st,post)

    # 5) Posture alert tracking
    ts=cf/vfps if vfps>0 else cf/25.0
    ai=palert.update(post,cf,ts)

    # 6) Excel (with YOLO keypoints + alerts)
    if xl and cf%LOG_EVERY_N==0:
        xl.log(cf,ts,pl,w,h,wd,post,is_st,ykp,ang,still.mpx,ai)

    # 7) Draw
    d_ybox(frame,ybb,post)
    if pl:
        d_skel(frame,pl,w,h,wd.get("locked",False) if wd else False)
        d_meas(frame,pl,w,h,wd)
    d_posture(frame,post,is_st,still.mpx,still.prog,w,h)
    d_alert_banner(frame,ai,w,h)
    d_weight(frame,wd,w,h)
    d_hud(frame,fps,pau,w,h)
    d_prog(frame,cf,totf,w,h)

    disp=cv2.resize(frame,(SCREEN_W,SCREEN_H),interpolation=cv2.INTER_LINEAR)
    cv2.imshow(WINDOW_NAME,disp)

    k=cv2.waitKey(fdel)&0xFF
    if k in(ord('q'),ord('Q'),27): break
    elif k in(ord('f'),ord('F')):
        is_fs=not is_fs
        cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if is_fs else cv2.WINDOW_NORMAL)
    elif k in(ord('p'),ord('P')): pau=not pau
    elif k in(ord('r'),ord('R')):
        west.reset()
        if xl: xl.ev(cf,cf/max(vfps,1),"RE-MEASURE")
        print("[WEIGHT] Cleared — sit still to re-measure")
    elif k in(ord('w'),ord('W')):
        _di=(_di+1)%len(DP); WEIGHT_DENSITY=DP[_di]; west.reset()
        print(f"[WEIGHT] density → {WEIGHT_DENSITY:.2f} (re-measuring)")
    elif k in(ord('s'),ord('S')):
        _sn+=1;p=f"screenshots/shot_{_sn:04d}.jpg"
        cv2.imwrite(p,frame);print(f"[SAVED] {p}")

# ══════════════════════════════════════════════════════════
#  CLEANUP
# ══════════════════════════════════════════════════════════
cap.release(); pose_lm.close(); cv2.destroyAllWindows()
if xl: xl.close()
print("\n[DONE]")