# ========================================================================
# DRIVER MONITORING SYSTEM - FULL MERGED (STILL-GATED WEIGHT)
# Drowsiness (EAR+MAR) + Lean Detection + Weight Estimation + Audio
# MediaPipe (Face + Pose) + OpenCV + pygame
# ========================================================================
# Weight: collected ONLY while driver sits STILL + CENTER
# Locks to trimmed-mean after enough still-frames.
# Auto-resets when driver leaves (no pose for N frames).
# ========================================================================
# CONTROLS
#   F - fullscreen toggle       P - pause/resume
#   C - recalibrate lean        M - mute audio
#   W - cycle weight density    R - reset weight (re-measure)
#   Q / ESC - quit
# ========================================================================

import sys, time, os, urllib.request, math, collections, threading
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import RunningMode

# ══════════════════════════════════════════════════════════
# >>>  CHANGE THIS TO YOUR VIDEO FILE PATH  <<<
# ══════════════════════════════════════════════════════════
VIDEO_PATH  = "path/to/video.mp4"
LOOP_VIDEO  = True
WINDOW_NAME = "Driver Monitoring System"
SCREEN_W    = 1920
SCREEN_H    = 1080

# ── Weight calibration ────────────────────────────────────
WEIGHT_DENSITY = 0.85     # kg/L effective density
WEIGHT_MIN     = 45.0      # clamp floor (kg)
WEIGHT_MAX     = 200.0     # clamp ceiling (kg)

# ── Still-gated baseline config ───────────────────────────
BASELINE_SAMPLES = 40      # still-frames needed to lock weight
BASELINE_TRIM    = 0.15    # trim top/bottom 15% before averaging
STILL_PX_THRESH  = 4.0     # avg keypoint motion (px) to count as "still"
STILL_MIN_FRAMES = 12      # consecutive still frames before "is_still"

# ── Driver-change detection ───────────────────────────────
NO_POSE_RESET_FRAMES = 45  # ~1.5s at 30fps — no pose → assume driver left
SHOULDER_CHANGE_CM   = 8.0 # if shoulder width jumps by this much → new driver

# ── Excel logging ─────────────────────────────────────────
EXCEL_DIR     = "excel_output"
EXCEL_ENABLED = True
LOG_EVERY_N   = 5
# ══════════════════════════════════════════════════════════

# ── Fullscreen window before anything else ────────────────
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
_boot = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
cv2.putText(_boot, "Driver Monitoring System — Loading...",
            (SCREEN_W//2-360, SCREEN_H//2),
            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,255,180), 2, cv2.LINE_AA)
cv2.imshow(WINDOW_NAME, _boot)
cv2.waitKey(1)
is_fullscreen = True

# ══════════════════════════════════════════════════════════
# 1.  PYGAME AUDIO
# ══════════════════════════════════════════════════════════
try:
    import pygame, pygame.sndarray
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.mixer.init()
    AUDIO_OK = True
    print("[OK] pygame audio initialised")
except Exception as e:
    AUDIO_OK = False
    print(f"[WARN] pygame audio failed: {e}")

def make_tone(freq, ms, vol=0.8):
    sr=44100; n=int(sr*ms/1000); t=np.linspace(0,ms/1000,n,False)
    w=np.sin(2*np.pi*freq*t); f=int(sr*0.005)
    w[:f]*=np.linspace(0,1,f); w[-f:]*=np.linspace(1,0,f)
    mono=(w*vol*32767).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack((mono,mono)))

if AUDIO_OK:
    T_AL1=make_tone(1300,180,0.9); T_AL2=make_tone(900,180,0.9)
    T_WARN=make_tone(800,350,0.75)
    T_LH=make_tone(900,200,0.7); T_LL=make_tone(580,300,0.7)
    print("[OK] Audio tones generated")

audio_muted=False; _alock=threading.Lock(); _abusy=False

def _play(fn):
    global _abusy
    if audio_muted or not AUDIO_OK: return
    with _alock:
        if _abusy: return
        _abusy=True
    def _w():
        global _abusy
        try: fn()
        finally: _abusy=False
    threading.Thread(target=_w,daemon=True).start()

def play_alarm():
    def _f():
        for _ in range(3): T_AL1.play();time.sleep(0.19);T_AL2.play();time.sleep(0.19)
    _play(_f)
def play_warning(): _play(lambda: (T_WARN.play(),time.sleep(0.36)))
def play_sit():
    def _f(): T_LH.play();time.sleep(0.22);T_LL.play();time.sleep(0.32)
    _play(_f)

_ta=0.0; _tl=0.0
def trig_alarm(lvl):
    global _ta
    if time.time()-_ta<2.5: return
    _ta=time.time()
    if lvl=="DANGER": play_alarm()
    elif lvl=="WARNING": play_warning()
def trig_lean(lean):
    global _tl
    if lean=="CENTER": return
    if time.time()-_tl<3.0: return
    _tl=time.time(); play_sit()

# ══════════════════════════════════════════════════════════
# 2.  CONFIGS
# ══════════════════════════════════════════════════════════
EAR_THRESHOLD=0.22; MAR_THRESHOLD=0.55
EAR_CONSEC_FRAMES=20; MAR_CONSEC_FRAMES=15
SMOOTH_WINDOW=10
RIGHT_EYE=[33,160,158,133,153,144]; LEFT_EYE=[362,385,387,263,373,380]
MOUTH=[61,39,0,269,291,405,17,181]; NOSE_TIP=4

SHOULDER_THRESH=5.0; HEAD_TILT_THRESH=6.0
NOSE_OFFSET_THRESH=0.04; EAR_ASYM_THRESH=0.06; SHOULDER_EYE_THRESH=6.0
WEIGHTS={"shoulder":0.30,"head_tilt":0.25,"nose_offset":0.20,
         "ear_asym":0.15,"eye_shoulder":0.10}
SCORE_ENTER=0.55; SCORE_EXIT=0.30; ALPHA=0.25; CONSEC_CONFIRM=12
L_SHOULDER=11; R_SHOULDER=12; L_EAR_P=7; R_EAR_P=8; NOSE_P=0
L_EAR_F=234; R_EAR_F=454; L_EYE_OUT=33; R_EYE_OUT=263

# ── Weight estimation constants ───────────────────────────
REF_SHOULDER_CM = 39.5
REF_HEAD_CM     = 23.0
TORSO_DR = 0.66
ARM_DR   = 0.78
LEG_DR   = 0.74

P_NOSE=0; P_LSHO=11; P_RSHO=12; P_LELB=13; P_RELB=14
P_LWRI=15; P_RWRI=16; P_LHIP=23; P_RHIP=24
P_LKNE=25; P_RKNE=26; P_LANK=27; P_RANK=28
P_LEAR=7;  P_REAR=8
POSE_VIS_TH = 0.35

# ══════════════════════════════════════════════════════════
# 3.  DOWNLOAD MODELS
# ══════════════════════════════════════════════════════════
FACE_MODEL="face_landmarker.task"; POSE_MODEL="pose_landmarker_full.task"
FACE_URL=("https://storage.googleapis.com/mediapipe-models/"
          "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
POSE_URL=("https://storage.googleapis.com/mediapipe-models/"
          "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task")
def dl(url,fn):
    if not os.path.exists(fn): print(f"[INFO] Downloading {fn}..."); urllib.request.urlretrieve(url,fn)
    print(f"[OK] {fn} ready")
dl(FACE_URL,FACE_MODEL); dl(POSE_URL,POSE_MODEL)

# ══════════════════════════════════════════════════════════
# 4.  INIT MODELS
# ══════════════════════════════════════════════════════════
face_landmarker=mp_vision.FaceLandmarker.create_from_options(
    mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=RunningMode.IMAGE,num_faces=1,
        min_face_detection_confidence=0.6,min_face_presence_confidence=0.6,min_tracking_confidence=0.6))
pose_landmarker=mp_vision.PoseLandmarker.create_from_options(
    mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=RunningMode.IMAGE,num_poses=1,
        min_pose_detection_confidence=0.6,min_pose_presence_confidence=0.6,min_tracking_confidence=0.6))
print("[OK] All models ready")

# ══════════════════════════════════════════════════════════
# 5.  VIDEO CAPTURE
# ══════════════════════════════════════════════════════════
if not os.path.exists(VIDEO_PATH):
    print(f"[ERROR] File not found: {VIDEO_PATH}"); sys.exit(1)
cap=cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened(): print(f"[ERROR] Cannot open: {VIDEO_PATH}"); sys.exit(1)
video_fps=cap.get(cv2.CAP_PROP_FPS)
total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_delay=max(1,int(1000/video_fps)) if video_fps>0 else 33
dur=total_frames/video_fps if video_fps>0 else 0
print(f"[OK] {os.path.basename(VIDEO_PATH)}  FPS={video_fps:.1f}  {int(dur//60):02d}:{int(dur%60):02d}")

# ══════════════════════════════════════════════════════════
# 6.  MATH HELPERS
# ══════════════════════════════════════════════════════════
def edist(a,b): return math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2)
def gpx(lms,i,w,h): return (int(lms[i].x*w),int(lms[i].y*h))
def ptN(lms,i): return np.array([lms[i].x,lms[i].y])
def pt(lms,i,w,h): return np.array([lms[i].x*w,lms[i].y*h])
def adeg(p1,p2): d=p2-p1; return math.degrees(math.atan2(d[1],d[0]))
def d2(a,b): return float(np.linalg.norm(a-b))
def EAR(lms,idx,w,h):
    p=[gpx(lms,i,w,h) for i in idx]
    return (edist(p[1],p[5])+edist(p[2],p[4]))/(2*edist(p[0],p[3])+1e-6)
def MAR(lms,idx,w,h):
    p=[gpx(lms,i,w,h) for i in idx]
    return (edist(p[1],p[7])+edist(p[2],p[6])+edist(p[3],p[5]))/(3*edist(p[0],p[4])+1e-6)
class EMA:
    def __init__(self,a=ALPHA): self.a=a; self.v=None
    def update(self,x):
        self.v=x if self.v is None else (1-self.a)*self.v+self.a*x; return self.v
    def reset(self): self.v=None

def ecyl_L(r1,r2,h): return math.pi*r1*r2*h/1000.0
def sph_L(r):        return (4.0/3.0)*math.pi*r**3/1000.0

# ══════════════════════════════════════════════════════════
# 7A.  STILLNESS DETECTOR
#      Tracks frame-to-frame motion of 5 core keypoints.
#      Returns True after STILL_MIN_FRAMES consecutive
#      low-motion frames (avg displacement ≤ STILL_PX_THRESH).
# ══════════════════════════════════════════════════════════
class StillnessDetector:
    TRACK = [P_NOSE, P_LSHO, P_RSHO, P_LHIP, P_RHIP]

    def __init__(self):
        self.prev = None
        self.run  = 0        # consecutive still frames
        self.mpx  = 0.0      # last avg motion (px)

    def update(self, pl, w, h):
        if pl is None:
            self.prev = None
            self.run  = 0
            self.mpx  = 0.0
            return False

        pts = {}
        for i in self.TRACK:
            lm = pl[i]
            vis = getattr(lm, "visibility", getattr(lm, "presence", 1.0))
            if vis >= POSE_VIS_TH:
                pts[i] = (lm.x * w, lm.y * h)

        if self.prev is None or len(pts) < 3:
            self.prev = pts
            self.run  = 0
            return False

        common = [i for i in pts if i in self.prev]
        if not common:
            self.prev = pts
            self.run  = 0
            return False

        self.mpx = sum(edist(pts[i], self.prev[i]) for i in common) / len(common)
        self.prev = pts
        self.run = self.run + 1 if self.mpx <= STILL_PX_THRESH else 0
        return self.run >= STILL_MIN_FRAMES

    @property
    def prog(self):
        return min(1.0, self.run / max(STILL_MIN_FRAMES, 1))

    def reset(self):
        self.prev = None
        self.run  = 0
        self.mpx  = 0.0


# ══════════════════════════════════════════════════════════
# 7B.  BASELINE WEIGHT ESTIMATOR
#      Collects raw weight samples ONLY from "good" frames
#      (still + CENTER lean + hips visible + conf ≥ 0.70),
#      then locks to their trimmed average.
#      Auto-resets when driver changes.
# ══════════════════════════════════════════════════════════
class BaselineWeightEstimator:
    def __init__(self, n=BASELINE_SAMPLES, trim=BASELINE_TRIM):
        self.n    = n
        self.trim = trim
        self.samp = []       # raw weight samples from still frames
        self.lk   = None     # locked weight (None until enough samples)
        self._lv  = None     # live EMA while not locked
        self._last_sho_cm = None  # for driver-change detection

    @property
    def locked(self):
        return self.lk is not None

    @property
    def prog(self):
        return min(1.0, len(self.samp) / max(self.n, 1))

    def reset(self):
        self.samp = []
        self.lk   = None
        self._lv  = None
        self._last_sho_cm = None

    def _trimmed_mean(self):
        v = sorted(self.samp)
        k = int(len(v) * self.trim)
        core = v[k:len(v)-k] if len(v) - 2*k >= 1 else v
        return sum(core) / len(core)

    def update(self, raw, good, sho_cm=None):
        """
        raw   : instantaneous weight estimate (kg)
        good  : True if frame qualifies (still + center + hips + conf)
        sho_cm: current shoulder width in cm (for new-driver detection)
        Returns the weight to display (locked or live EMA).
        """
        # ── New-driver detection via shoulder-width jump ──
        if sho_cm is not None and self._last_sho_cm is not None:
            delta = abs(sho_cm - self._last_sho_cm)
            if delta > SHOULDER_CHANGE_CM and self.locked:
                print(f"[WEIGHT] Shoulder Δ={delta:.1f}cm → NEW DRIVER detected, re-measuring")
                self.samp = []
                self.lk   = None
                self._lv  = None
        if sho_cm is not None:
            self._last_sho_cm = sho_cm

        # ── If already locked, return the locked value ────
        if self.lk is not None:
            return self.lk

        # ── Live EMA while collecting ─────────────────────
        self._lv = raw if self._lv is None else 0.85 * self._lv + 0.15 * raw

        # ── Collect sample if frame is good ───────────────
        if good:
            self.samp.append(raw)
            if len(self.samp) >= self.n:
                self.lk = self._trimmed_mean()
                print(f"[WEIGHT] LOCKED → {self.lk:.1f} kg  ({len(self.samp)} still-frames)")
                return self.lk

        return self._lv


still_det = StillnessDetector()
baseline  = BaselineWeightEstimator()


# ══════════════════════════════════════════════════════════
# 7C.  WEIGHT ESTIMATION (still-gated)
#      Returns raw volume-based weight + baseline info.
#      Baseline sample accepted ONLY when:
#        is_still AND lean=="CENTER" AND both hips visible AND conf≥0.70
# ══════════════════════════════════════════════════════════
def estimate_weight(pl, w, h, is_still, lean_st):
    """
    Estimate body weight from MediaPipe pose landmarks.
    Uses still-gated baseline: samples collected only when driver
    is sitting still in CENTER posture. Locks to trimmed-mean.
    Auto-resets if driver leaves and another arrives.
    """
    if pl is None:
        return None

    def P(i):
        lm = pl[i]
        vis = getattr(lm,"visibility",getattr(lm,"presence",1.0))
        return (lm.x*w, lm.y*h) if vis>=POSE_VIS_TH else None

    nose=P(P_NOSE)
    lsho=P(P_LSHO); rsho=P(P_RSHO)
    lelb=P(P_LELB); relb=P(P_RELB)
    lwri=P(P_LWRI); rwri=P(P_RWRI)
    lhip=P(P_LHIP); rhip=P(P_RHIP)
    lkne=P(P_LKNE); rkne=P(P_RKNE)
    lank=P(P_LANK); rank=P(P_RANK)
    lear=P(P_LEAR); rear=P(P_REAR)

    if not (lsho and rsho):
        return None

    conf=1.0
    sw_px = edist(lsho, rsho)

    if lhip and rhip:
        hw_px = edist(lhip, rhip)
    else:
        hw_px = sw_px*0.82; conf-=0.12

    msho=((lsho[0]+rsho[0])/2,(lsho[1]+rsho[1])/2)
    if lhip and rhip:
        mhip=((lhip[0]+rhip[0])/2,(lhip[1]+rhip[1])/2)
        torso_px=edist(msho,mhip)
    else:
        torso_px=sw_px*1.40; conf-=0.10

    if lear and rear:
        head_px=edist(lear,rear)/0.70
    else:
        head_px=sw_px*0.55; conf-=0.10

    def avg(a,b,fb):
        v=[x for x in (a,b) if x is not None]
        return sum(v)/len(v) if v else fb

    ua_px=avg(edist(lsho,lelb) if lelb else None,
              edist(rsho,relb) if relb else None, sw_px*0.70)
    fa_px=avg(edist(lelb,lwri) if (lelb and lwri) else None,
              edist(relb,rwri) if (relb and rwri) else None, sw_px*0.58)
    ul_px=avg(edist(lhip,lkne) if (lhip and lkne) else None,
              edist(rhip,rkne) if (rhip and rkne) else None, sw_px*1.00)
    ll_px=avg(edist(lkne,lank) if (lkne and lank) else None,
              edist(rkne,rank) if (rkne and rank) else None, sw_px*0.95)

    scale_sho  = REF_SHOULDER_CM / max(sw_px,1.0)
    scale_head = REF_HEAD_CM     / max(head_px,1.0)
    head_ok = (0.05 < scale_head < 0.55) and (head_px > 20)
    scale = (0.4*scale_sho + 0.6*scale_head) if head_ok else scale_sho

    def cl(v,lo,hi): return max(lo,min(hi,v))
    sw_cm = cl(sw_px*scale, 24,58)
    hw_cm = cl(hw_px*scale, 18,65)
    torso = cl(torso_px*scale, 28,82)
    ua    = cl(ua_px*scale, 18,52)
    fa    = cl(fa_px*scale, 14,42)
    ul    = cl(ul_px*scale, 22,62)
    ll    = cl(ll_px*scale, 18,56)

    # ── Hip-width floor clamp (IR/cabin cameras lose hips) ────────────────
    hw_cm = max(hw_cm, sw_cm * 0.72)

    # ── Volume model ──────────────────────────────────────────────────────
    v_head  = sph_L(REF_HEAD_CM/2.0)
    r1_t    = sw_cm/2.0
    v_torso = ecyl_L(r1_t, r1_t*TORSO_DR, torso)
    r_a     = 3.5
    v_arms  = 2*(ecyl_L(r_a,r_a*ARM_DR,ua)+ecyl_L(r_a*0.85,r_a*0.85*ARM_DR,fa))
    r1_th   = hw_cm/4.0; r1_ll=r1_th*0.70
    v_legs  = 2*(ecyl_L(r1_th,r1_th*LEG_DR,ul)+ecyl_L(r1_ll,r1_ll*LEG_DR,ll))
    v_total = v_head+v_torso+v_arms+v_legs

    raw = float(np.clip(v_total * WEIGHT_DENSITY, WEIGHT_MIN, WEIGHT_MAX))
    fc  = float(np.clip(conf, 0.3, 1.0))

    # ── Baseline gate: still + CENTER + both hips + high conf ─────────────
    good = (is_still
            and lean_st == "CENTER"
            and lhip is not None
            and rhip is not None
            and fc >= 0.70)

    w_kg = baseline.update(raw, good, sho_cm=sw_cm)

    return {
        "weight_kg":   w_kg,
        "weight_lo":   w_kg * 0.96,
        "weight_hi":   w_kg * 1.04,
        "volume_L":    v_total,
        "scale":       scale,
        "shoulder_cm": sw_cm,
        "hip_cm":      hw_cm,
        "conf":        fc,
        "locked":      baseline.locked,
        "lock_prog":   baseline.prog,
        "sampling":    good,
        "seg": {"Head":v_head,"Torso":v_torso,"Arms":v_arms,"Legs":v_legs},
        "torso_cm": torso, "ua_cm": ua, "fa_cm": fa,
        "ul_cm": ul, "ll_cm": ll,
    }


# ══════════════════════════════════════════════════════════
# 7D.  EXCEL LOGGER
# ══════════════════════════════════════════════════════════
class ExcelLogger:
    KP_COLS = [
        ("nose", P_NOSE), ("l_ear", P_LEAR), ("r_ear", P_REAR),
        ("l_sho", P_LSHO), ("r_sho", P_RSHO),
        ("l_elb", P_LELB), ("r_elb", P_RELB),
        ("l_wri", P_LWRI), ("r_wri", P_RWRI),
        ("l_hip", P_LHIP), ("r_hip", P_RHIP),
        ("l_kne", P_LKNE), ("r_kne", P_RKNE),
        ("l_ank", P_LANK), ("r_ank", P_RANK),
    ]

    def __init__(self, out_dir):
        self.ok = False
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
            self._Font = Font; self._Fill = PatternFill; self._Align = Alignment
        except Exception as e:
            print(f"[EXCEL] openpyxl not available: {e}"); return

        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(out_dir, f"driver_log_{stamp}.xlsx")
        self.wb = Workbook()

        # Sheet 1: Keypoints
        self.ws_kp = self.wb.active
        self.ws_kp.title = "Keypoints"
        kp_header = ["Frame", "Time_s"]
        for name, _ in self.KP_COLS:
            kp_header += [f"{name}_x", f"{name}_y", f"{name}_vis"]
        self.ws_kp.append(kp_header)

        # Sheet 2: Distances (+ Still / Locked columns)
        self.ws_di = self.wb.create_sheet("Distances")
        self.ws_di.append([
            "Frame", "Time_s",
            "Shoulder_px", "Shoulder_cm",
            "Torso_px",    "Torso_cm",
            "Hip_px",      "Hip_cm",
            "UpperArm_px", "UpperArm_cm",
            "Forearm_px",  "Forearm_cm",
            "UpperLeg_px", "UpperLeg_cm",
            "LowerLeg_px", "LowerLeg_cm",
            "Scale_cm_px", "Weight_kg", "Volume_L",
            "Locked", "Still", "Lean", "Motion_px",
        ])

        # Sheet 3: Alerts
        self.ws_al = self.wb.create_sheet("Alerts")
        self.ws_al.append([
            "Frame", "Time_s", "Alert_Type", "Detail",
            "EAR", "MAR", "Lean", "Alert_Level",
        ])

        self._style_headers()
        self._rows_since_flush = 0
        self._last_alert_state = {"drowsy": False, "yawning": False, "lean": "CENTER"}
        self._weight_was_locked = False
        self.ok = True
        print(f"[EXCEL] Logging to: {self.path}")

    def _style_headers(self):
        bold  = self._Font(bold=True, color="FFFFFF", name="Arial", size=10)
        fill  = self._Fill("solid", start_color="2E5A88")
        align = self._Align(horizontal="center", vertical="center")
        for ws in (self.ws_kp, self.ws_di, self.ws_al):
            for cell in ws[1]:
                cell.font = bold; cell.fill = fill; cell.alignment = align
            ws.freeze_panes = "A2"

    def log_frame(self, frame_no, t_s, pl, w, h, wdata, ear, mar,
                  lean, alert_level, drowsy, yawning, is_still, motion_px):
        if not self.ok:
            return

        # Sheet 1 — keypoints
        def kp(idx):
            if pl is None or idx >= len(pl): return ("","","")
            lm = pl[idx]
            vis = getattr(lm, "visibility", getattr(lm, "presence", 1.0))
            return (round(lm.x * w, 1), round(lm.y * h, 1), round(vis, 3))

        kp_row = [frame_no, round(t_s, 2)]
        for _, idx in self.KP_COLS:
            kp_row += list(kp(idx))
        self.ws_kp.append(kp_row)

        # Sheet 2 — distances
        if wdata is not None:
            sc = wdata["scale"]
            def pxcm(cm_val):
                px_val = cm_val / sc if sc > 0 else 0
                return round(px_val, 1), round(cm_val, 1)
            sw_px, sw_cm = pxcm(wdata["shoulder_cm"])
            hw_px, hw_cm = pxcm(wdata["hip_cm"])
            to_px, to_cm = pxcm(wdata["torso_cm"])
            ua_px, ua_cm = pxcm(wdata["ua_cm"])
            fa_px, fa_cm = pxcm(wdata["fa_cm"])
            ul_px, ul_cm = pxcm(wdata["ul_cm"])
            ll_px, ll_cm = pxcm(wdata["ll_cm"])
            self.ws_di.append([
                frame_no, round(t_s, 2),
                sw_px, sw_cm, to_px, to_cm, hw_px, hw_cm,
                ua_px, ua_cm, fa_px, fa_cm, ul_px, ul_cm, ll_px, ll_cm,
                round(sc, 5), round(wdata["weight_kg"], 1), round(wdata["volume_L"], 1),
                "YES" if wdata.get("locked") else "no",
                "YES" if is_still else "no",
                lean,
                round(motion_px, 2),
            ])

            # Log baseline-locked event
            if wdata.get("locked") and not self._weight_was_locked:
                self.ws_al.append([
                    frame_no, round(t_s, 2), "BASELINE_LOCKED",
                    f"Weight locked at {wdata['weight_kg']:.1f} kg",
                    "", "", lean, alert_level,
                ])
            self._weight_was_locked = wdata.get("locked", False)

        # Sheet 3 — alerts (state-change only)
        events = []
        if drowsy and not self._last_alert_state["drowsy"]:
            events.append(("DROWSY", "Eyes closed > threshold"))
        if yawning and not self._last_alert_state["yawning"]:
            events.append(("YAWN", "Mouth open > threshold"))
        if lean != self._last_alert_state["lean"] and lean != "CENTER":
            events.append(("LEAN", f"Leaning {lean}"))
        for atype, detail in events:
            self.ws_al.append([
                frame_no, round(t_s, 2), atype, detail,
                round(ear, 3), round(mar, 3), lean, alert_level,
            ])
        self._last_alert_state = {"drowsy": drowsy, "yawning": yawning, "lean": lean}

        self._rows_since_flush += 1
        if self._rows_since_flush >= 200:
            self.flush(); self._rows_since_flush = 0

    def log_event(self, frame_no, t_s, event_type, detail=""):
        """Log a one-off event (e.g. DRIVER_CHANGE, RE-MEASURE)."""
        if not self.ok: return
        self.ws_al.append([frame_no, round(t_s, 2), event_type, detail,
                           "", "", "", ""])

    def flush(self):
        if not self.ok: return
        try: self.wb.save(self.path)
        except PermissionError: print("[EXCEL] Cannot save — file is open in Excel.")
        except Exception as e: print(f"[EXCEL] Save error: {e}")

    def close(self):
        if not self.ok: return
        for ws in (self.ws_kp, self.ws_di, self.ws_al):
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 18)
        self.flush()
        print(f"[EXCEL] Saved final log → {self.path}")


# ══════════════════════════════════════════════════════════
# 8.  STATE
# ══════════════════════════════════════════════════════════
ecf=0; yf=0
earh=collections.deque(maxlen=SMOOTH_WINDOW); marh=collections.deque(maxlen=SMOOTH_WINDOW)
ds={"drowsy":False,"yawning":False,"head_drop":False,"alert_level":"NORMAL"}
calib={k:0.0 for k in WEIGHTS}; calib["done"]=False
emas={k:EMA() for k in WEIGHTS}
lean_state="CENTER"; lsL=0.0; lsR=0.0; cL=0; cR=0

# Driver-change: count consecutive no-pose frames
no_pose_count = 0

def lean_sigs(fl,pl,w,h):
    s={k:0.0 for k in WEIGHTS}
    if pl:
        ls=pt(pl,L_SHOULDER,w,h); rs=pt(pl,R_SHOULDER,w,h); s["shoulder"]=adeg(rs,ls)
    if fl:
        le=ptN(fl,L_EYE_OUT); re=ptN(fl,R_EYE_OUT)
        s["head_tilt"]=math.degrees(math.atan2(re[1]-le[1],re[0]-le[0]))
        nose=ptN(fl,NOSE_TIP); lea=ptN(fl,L_EAR_F); rea=ptN(fl,R_EAR_F)
        s["nose_offset"]=-(nose[0]-(lea[0]+rea[0])/2)
    if fl and pl:
        lep=ptN(pl,L_EAR_P); rep=ptN(pl,R_EAR_P); np_=ptN(pl,NOSE_P)
        dl_=d2(np_,lep); dr=d2(np_,rep); s["ear_asym"]=(dr-dl_)/(dl_+dr+1e-6)
        ls=ptN(pl,L_SHOULDER); rs=ptN(pl,R_SHOULDER); smid=(ls+rs)/2
        le=ptN(fl,L_EYE_OUT); re=ptN(fl,R_EYE_OUT); emid=(le+re)/2; vec=emid-smid
        s["eye_shoulder"]=-math.degrees(math.atan2(vec[1],vec[0]+1e-6))
    return s

def calibrate(sig):
    for k in WEIGHTS: calib[k]=sig[k]
    calib["done"]=True
    for e in emas.values(): e.reset()
    print("[CALIBRATED]")

def score_sig(key,raw):
    c=raw-calib[key]; sm=emas[key].update(c)
    t={"shoulder":SHOULDER_THRESH,"head_tilt":HEAD_TILT_THRESH,
       "nose_offset":NOSE_OFFSET_THRESH,"ear_asym":EAR_ASYM_THRESH,
       "eye_shoulder":SHOULDER_EYE_THRESH}[key]
    def cf(v,t): return 0.0 if abs(v)<t else min(1.0,(abs(v)-t)/t)
    return (cf(sm,t),0.0) if sm>0 else (0.0,cf(sm,t))

# ══════════════════════════════════════════════════════════
# 9.  DRAWING
# ══════════════════════════════════════════════════════════
POSE_PAIRS=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),
            (23,25),(25,27),(24,26),(26,28)]
LC={"LEFT":(50,80,255),"RIGHT":(255,100,30),"CENTER":(30,220,90)}
FS=0.38; FT=1

def put(frm,txt,pos,col,scale=FS,thick=FT):
    cv2.putText(frm,txt,pos,cv2.FONT_HERSHEY_SIMPLEX,scale,col,thick,cv2.LINE_AA)

def panel(frm,x1,y1,x2,y2,col=(15,15,15),alpha=0.45):
    ov=frm.copy(); cv2.rectangle(ov,(x1,y1),(x2,y2),col,-1)
    cv2.addWeighted(ov,alpha,frm,1-alpha,0,frm)

def d_eyes(frm,lms,w,h,ear):
    col=(0,220,0) if ear>EAR_THRESHOLD else (0,0,220)
    for eye in [RIGHT_EYE,LEFT_EYE]:
        pts=[gpx(lms,i,w,h) for i in eye]
        for j in range(len(pts)): cv2.line(frm,pts[j],pts[(j+1)%len(pts)],col,1)

def d_mouth(frm,lms,w,h,mar):
    col=(0,140,255) if mar>MAR_THRESHOLD else (0,200,140)
    pts=[gpx(lms,i,w,h) for i in MOUTH]
    for j in range(len(pts)): cv2.line(frm,pts[j],pts[(j+1)%len(pts)],col,1)

def d_skel(frm,pl,w,h,locked):
    col=(80,200,120) if locked else (220,160,60)
    for (a,b) in POSE_PAIRS:
        if a<len(pl) and b<len(pl):
            cv2.line(frm,tuple(pt(pl,a,w,h).astype(int)),tuple(pt(pl,b,w,h).astype(int)),col,1)

def d_sline(frm,pl,w,h,ang):
    ls=pt(pl,L_SHOULDER,w,h).astype(int); rs=pt(pl,R_SHOULDER,w,h).astype(int)
    cv2.line(frm,tuple(ls),tuple(rs),(0,220,220),1)
    mid=((int(ls[0])+int(rs[0]))//2,(int(ls[1])+int(rs[1]))//2-8)
    put(frm,f"S:{ang:.1f}",mid,(0,220,220))

def d_eline(frm,fl,w,h,ang):
    le=pt(fl,L_EYE_OUT,w,h).astype(int); re=pt(fl,R_EYE_OUT,w,h).astype(int)
    cv2.line(frm,tuple(le),tuple(re),(220,180,0),1)
    mid=((int(le[0])+int(re[0]))//2,(int(le[1])+int(re[1]))//2-8)
    put(frm,f"H:{ang:.1f}",mid,(220,180,0))

def d_eyebar(frm,ef,w,h):
    bw=160; bh=10; bx=w//2-bw//2; by=h-120
    pct=min(1.0,ef/EAR_CONSEC_FRAMES); fill=int(pct*bw)
    col=(0,0,200) if pct>=1 else (0,140,255) if pct>0.5 else (0,200,140)
    cv2.rectangle(frm,(bx,by),(bx+bw,by+bh),(30,30,30),-1)
    cv2.rectangle(frm,(bx,by),(bx+fill,by+bh),col,-1)
    cv2.rectangle(frm,(bx,by),(bx+bw,by+bh),(80,80,80),1)
    put(frm,f"EYE:{ef}/{EAR_CONSEC_FRAMES}",(bx,by-4),col)

def d_scorebar(frm,sl,sr,w,h):
    bw=180; bh=10; bx=w//2-bw//2; by=h-100; cx=bx+bw//2
    cv2.rectangle(frm,(bx,by),(bx+bw,by+bh),(30,30,30),-1)
    cv2.line(frm,(cx,by),(cx,by+bh),(160,160,160),1)
    cv2.rectangle(frm,(cx-int(sl*bw/2),by+1),(cx,by+bh-1),(50,80,255),-1)
    cv2.rectangle(frm,(cx,by+1),(cx+int(sr*bw/2),by+bh-1),(255,100,30),-1)
    put(frm,"L",(bx-14,by+9),(50,80,255))
    put(frm,"R",(bx+bw+3,by+9),(255,100,30))

def d_arrow(frm,lean,w,h):
    cx=w//2; cy=h-70
    if lean=="LEFT":
        cv2.arrowedLine(frm,(cx-10,cy),(cx-60,cy),(50,80,255),3,tipLength=0.4)
        put(frm,"LEAN LEFT",(cx-130,cy+20),(50,80,255),0.5,2)
    elif lean=="RIGHT":
        cv2.arrowedLine(frm,(cx+10,cy),(cx+60,cy),(255,100,30),3,tipLength=0.4)
        put(frm,"LEAN RIGHT",(cx+10,cy+20),(255,100,30),0.5,2)
    else:
        put(frm,"CENTER",(cx-36,cy+20),(30,220,90),0.5,2)

def d_progress(frm,cf,tf,paused,w,h):
    pct=cf/max(tf,1); bw=w-20; bx=10; by=h-6
    cv2.rectangle(frm,(bx,by),(bx+bw,by+5),(50,50,50),-1)
    cv2.rectangle(frm,(bx,by),(bx+int(pct*bw),by+5),(80,180,80),-1)
    cs=cf/video_fps if video_fps>0 else 0; ts=tf/video_fps if video_fps>0 else 0
    txt=f"{int(cs//60):02d}:{int(cs%60):02d}/{int(ts//60):02d}:{int(ts%60):02d}"
    if paused: txt+=" [P]"
    put(frm,txt,(bx,by-3),(160,160,160),0.32)

def d_weight_panel(frm, wd, w, h, is_still):
    """
    Weight panel — top-right corner.
    Shows LOCKED weight (green) or MEASURING progress (blue).
    """
    if wd is None:
        # No pose — show placeholder
        PW = 168; x1 = w - PW - 10; y1 = 175
        panel(frm, x1, y1, x1+PW, y1+40, col=(30,20,20), alpha=0.5)
        put(frm, "NO POSE", (x1+6, y1+28), (0,120,255), 0.4, 1)
        return

    PW, PH = 168, 175
    x1 = w - PW - 10
    y1 = 175
    x2 = x1 + PW
    y2 = y1 + PH

    lk = wd.get("locked", False)
    sa = wd.get("sampling", False)

    panel(frm, x1, y1, x2, y2, col=(20,20,28), alpha=0.45)

    # Top accent bar — green=locked, blue=measuring
    bc = (70,170,90) if lk else (40,160,220)
    cv2.rectangle(frm,(x1,y1),(x2,y1+20),bc,-1)
    put(frm,"WEIGHT (LOCKED)" if lk else "WEIGHT (MEASURING)",
        (x1+6,y1+14),(0,0,0),0.36,1)
    put(frm,f"{int(wd['conf']*100)}%",(x2-34,y1+14),(0,0,0),0.38,1)

    # Big weight number
    wc = (80,230,120) if lk else (140,200,160)
    put(frm,f"{wd['weight_kg']:.1f}",(x1+6,y1+50),wc,0.95,2)
    put(frm,"kg",(x1+95,y1+50),(150,150,150),0.45,1)
    put(frm,f"{wd['weight_kg']*2.205:.0f} lb | {wd['weight_lo']:.0f}-{wd['weight_hi']:.0f}",
        (x1+6,y1+66),(150,150,150),0.34,1)

    cv2.line(frm,(x1+6,y1+74),(x2-6,y1+74),(60,60,70),1)

    if lk:
        # ── Locked: show body stats + segment bars ────────
        put(frm,f"Vol : {wd['volume_L']:.1f} L",(x1+6,y1+90),(200,200,210),0.36,1)
        put(frm,f"Sho : {wd['shoulder_cm']:.1f} cm",(x1+6,y1+105),(200,200,210),0.36,1)
        segs=list(wd["seg"].items())
        mv=max(v for _,v in segs)
        for i,(name,val) in enumerate(segs):
            by=y1+118+i*8
            bw=int((val/max(mv,1))*60)
            put(frm,name[0],(x1+6,by+5),(140,140,150),0.32,1)
            cv2.rectangle(frm,(x1+16,by),(x1+16+bw,by+5),(90,170,230),-1)
        put(frm,"R = re-measure",(x1+6,y1+160),(120,130,150),0.30,1)
    else:
        # ── Measuring: show progress bar ──────────────────
        pr = wd.get("lock_prog", 0)
        sc = (80,220,140) if sa else (0,170,255)
        put(frm,"Collecting (still)..." if sa else "Waiting: sit still",
            (x1+6,y1+90),sc,0.32,1)

        # Progress bar
        bx, by, bwid = x1+6, y1+104, PW-12
        cv2.rectangle(frm,(bx,by),(bx+bwid,by+10),(40,45,60),-1)
        cv2.rectangle(frm,(bx,by),(bx+int(pr*bwid),by+10),(40,180,220),-1)
        cv2.rectangle(frm,(bx,by),(bx+bwid,by+10),(90,100,120),1)
        put(frm,f"Baseline: {int(pr*100)}%",(x1+6,y1+130),(160,180,200),0.34,1)
        put(frm,f"({len(baseline.samp)}/{BASELINE_SAMPLES} still-frames)",
            (x1+6,y1+145),(120,130,150),0.30,1)

        # Stillness indicator
        st_col = (30,220,90) if is_still else (0,160,255)
        put(frm,"STILL" if is_still else "MOVING",
            (x1+6,y1+162),st_col,0.34,1)
        put(frm,f"R = re-measure",(x1+80,y1+162),(120,130,150),0.30,1)

def d_hud(frm,ear,mar,dst,lean,sl,sr,fps,cal,muted,paused,fs,w,h):
    alert=dst["alert_level"]
    # LEFT panel — drowsiness
    panel(frm,8,8,210,175,alpha=0.35)
    tc=(0,80,255) if alert=="DANGER" else (0,180,255) if alert=="WARNING" else (0,220,140)
    fs_t="[F]" if fs else "[W]"
    rows=[
        (f"DROWSY {fs_t}",tc),
        (f"EAR:{ear:.2f}(>{EAR_THRESHOLD})",(0,200,0) if ear>EAR_THRESHOLD else (0,60,220)),
        (f"MAR:{mar:.2f}(>{MAR_THRESHOLD})",(0,140,255) if mar>MAR_THRESHOLD else (160,160,160)),
        (f"Eye:{ecf}/{EAR_CONSEC_FRAMES}",(0,60,220) if dst["drowsy"] else (160,160,160)),
        (f"Yawn:{yf}/{MAR_CONSEC_FRAMES}",(0,140,255) if dst["yawning"] else (160,160,160)),
        (f"{'MUTED' if muted else alert}",tc),
    ]
    for i,(t,c) in enumerate(rows):
        put(frm,t,(14,26+i*21),c)

    # RIGHT panel — lean
    lc=LC[lean]
    panel(frm,w-195,8,w-8,160,alpha=0.35)
    rows2=[
        ("LEAN",lc),
        (f"Cal:{'Y' if cal else 'N-press C'}",(0,200,100) if cal else (0,100,220)),
        (f"L:{sl:.2f} R:{sr:.2f}",(160,160,160)),
        (f"{lean}",lc),
        (f"{'MUTED' if muted else 'ALERT ON'}",(120,120,120) if muted else (0,200,100)),
        (f"FPS:{fps:.0f}",(140,140,140)),
    ]
    for i,(t,c) in enumerate(rows2):
        put(frm,t,(w-190,26+i*21),c)

    # Bottom alert banner
    if alert=="DANGER":
        cv2.rectangle(frm,(0,h-38),(w,h-12),(0,0,160),-1)
        put(frm,"!! WAKE UP — EYES CLOSED !!",(w//2-160,h-18),(255,255,255),0.55,2)
    elif alert=="WARNING":
        cv2.rectangle(frm,(0,h-38),(w,h-12),(0,100,200),-1)
        put(frm,"WARNING — Stay Alert",(w//2-110,h-18),(255,255,255),0.55,2)
    if lean in ("LEFT","RIGHT") and alert=="NORMAL":
        cv2.rectangle(frm,(0,h-38),(w,h-12),(90,50,0),-1)
        put(frm,f"SIT STRAIGHT — Leaning {lean}",(w//2-140,h-18),(255,220,0),0.55,2)

    put(frm,"F=Full P=Pause C=Cal M=Mute W=Density R=Reweigh Q=Quit",
        (w-380,h-18),(100,100,100),0.30)

# ══════════════════════════════════════════════════════════
# 10.  MAIN LOOP
# ══════════════════════════════════════════════════════════
paused=False; cf=0; prev=time.time()
ds={"drowsy":False,"yawning":False,"alert_level":"NORMAL"}

DENSITY_PRESETS = [1.10, 1.20, 1.28, 1.36, 1.45]
_density_idx = DENSITY_PRESETS.index(1.28) if 1.28 in DENSITY_PRESETS else 2

excel = ExcelLogger(EXCEL_DIR) if EXCEL_ENABLED else None

while True:
    if paused:
        key=cv2.waitKey(30)&0xFF
        if key in (ord('p'),ord('P')): paused=False
        elif key in (ord('q'),ord('Q'),27): break
        elif key in (ord('m'),ord('M')): audio_muted=not audio_muted
        elif key in (ord('f'),ord('F')):
            is_fullscreen=not is_fullscreen
            cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)
        continue

    ret,frame=cap.read(); cf+=1
    if not ret:
        if LOOP_VIDEO:
            cap.set(cv2.CAP_PROP_POS_FRAMES,0); cf=0; ecf=0; yf=0
            earh.clear(); marh.clear()
            baseline.reset(); still_det.reset()
            ds={"drowsy":False,"yawning":False,"alert_level":"NORMAL"}
            lean_state="CENTER"; cL=0; cR=0; no_pose_count=0; continue
        else: break

    now=time.time(); fps=1.0/max(now-prev,1e-9); prev=now
    h,w=frame.shape[:2]
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    mpi=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
    fr=face_landmarker.detect(mpi); pr=pose_landmarker.detect(mpi)
    fl=fr.face_landmarks[0] if fr.face_landmarks else None
    pl=pr.pose_landmarks[0] if pr.pose_landmarks else None

    # ── Driver-change detection (no pose → reset) ────────
    if pl is None:
        no_pose_count += 1
        if no_pose_count >= NO_POSE_RESET_FRAMES and baseline.locked:
            print(f"[WEIGHT] No pose for {no_pose_count} frames → DRIVER LEFT, resetting")
            t_s = cf / video_fps if video_fps > 0 else cf / 25.0
            if excel: excel.log_event(cf, t_s, "DRIVER_LEFT", "No pose detected, weight reset")
            baseline.reset()
            still_det.reset()
            no_pose_count = 0
    else:
        no_pose_count = 0

    # ── Stillness detection ──────────────────────────────
    is_still = still_det.update(pl, w, h)

    # ── Drowsiness ───────────────────────────────────────
    ear=0.35; mar=0.0
    if fl:
        ear=(EAR(fl,RIGHT_EYE,w,h)+EAR(fl,LEFT_EYE,w,h))/2
        earh.append(ear); ear=sum(earh)/len(earh)
        mar=MAR(fl,MOUTH,w,h); marh.append(mar); mar=sum(marh)/len(marh)
        d_eyes(frame,fl,w,h,ear); d_mouth(frame,fl,w,h,mar)

    ecf=ecf+1 if ear<EAR_THRESHOLD else max(0,ecf-1)
    yf=yf+1 if mar>MAR_THRESHOLD else max(0,yf-1)
    ds["drowsy"]=ecf>=EAR_CONSEC_FRAMES; ds["yawning"]=yf>=MAR_CONSEC_FRAMES
    sc=sum([ds["drowsy"],ds["yawning"]])
    ds["alert_level"]="DANGER" if sc>=2 else "WARNING" if sc==1 else "NORMAL"
    trig_alarm(ds["alert_level"])

    # ── Lean detection ───────────────────────────────────
    sigs=lean_sigs(fl,pl,w,h)
    if not calib["done"]: calibrate(sigs)
    tL=0.0; tR=0.0
    for k,wt in WEIGHTS.items():
        vL,vR=score_sig(k,sigs[k]); tL+=wt*vL; tR+=wt*vR
    lsL=tL; lsR=tR
    if lean_state=="CENTER":
        if lsL>=SCORE_ENTER: cL+=1; cR=0
        elif lsR>=SCORE_ENTER: cR+=1; cL=0
        else: cL=max(0,cL-1); cR=max(0,cR-1)
        if cL>=CONSEC_CONFIRM: lean_state="LEFT"; cL=0
        elif cR>=CONSEC_CONFIRM: lean_state="RIGHT"; cR=0
    else:
        if lean_state=="LEFT" and lsL<SCORE_EXIT: lean_state="CENTER"; cL=0; cR=0
        if lean_state=="RIGHT" and lsR<SCORE_EXIT: lean_state="CENTER"; cL=0; cR=0
    trig_lean(lean_state)

    # ── Weight estimation (still-gated) ──────────────────
    wdata = estimate_weight(pl, w, h, is_still, lean_state)

    # ── Excel logging ────────────────────────────────────
    if excel is not None and (cf % LOG_EVERY_N == 0):
        t_s = cf / video_fps if video_fps > 0 else cf / 25.0
        excel.log_frame(cf, t_s, pl, w, h, wdata, ear, mar,
                        lean_state, ds["alert_level"],
                        ds["drowsy"], ds["yawning"],
                        is_still, still_det.mpx)

    # ── Draw overlays ────────────────────────────────────
    if pl:
        d_skel(frame, pl, w, h, baseline.locked)
        d_sline(frame,pl,w,h,sigs["shoulder"]-calib["shoulder"])
    if fl: d_eline(frame,fl,w,h,sigs["head_tilt"]-calib["head_tilt"])
    d_eyebar(frame,ecf,w,h); d_scorebar(frame,lsL,lsR,w,h)
    d_arrow(frame,lean_state,w,h); d_progress(frame,cf,total_frames,paused,w,h)
    d_weight_panel(frame, wdata, w, h, is_still)
    d_hud(frame,ear,mar,ds,lean_state,lsL,lsR,fps,
          calib["done"],audio_muted,paused,is_fullscreen,w,h)

    # ── Show ─────────────────────────────────────────────
    display=cv2.resize(frame,(SCREEN_W,SCREEN_H),interpolation=cv2.INTER_LINEAR)
    cv2.imshow(WINDOW_NAME,display)

    key=cv2.waitKey(frame_delay)&0xFF
    if key in (ord('q'),ord('Q'),27): break
    elif key in (ord('f'),ord('F')):
        is_fullscreen=not is_fullscreen
        cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)
    elif key in (ord('p'),ord('P')): paused=not paused
    elif key in (ord('c'),ord('C')): calibrate(sigs)
    elif key in (ord('m'),ord('M')): audio_muted=not audio_muted
    elif key in (ord('r'),ord('R')):
        # Manual re-measure
        baseline.reset(); still_det.reset()
        t_s = cf / video_fps if video_fps > 0 else cf / 25.0
        if excel: excel.log_event(cf, t_s, "RE-MEASURE", "Manual reset via R key")
        print("[WEIGHT] Cleared — sit still to re-measure")
    elif key in (ord('w'),ord('W')):
        _density_idx=(_density_idx+1)%len(DENSITY_PRESETS)
        WEIGHT_DENSITY=DENSITY_PRESETS[_density_idx]
        baseline.reset(); still_det.reset()
        print(f"[WEIGHT] density → {WEIGHT_DENSITY:.2f} kg/L (re-measuring)")

# ══════════════════════════════════════════════════════════
# 11. CLEANUP
# ══════════════════════════════════════════════════════════
cap.release(); face_landmarker.close(); pose_landmarker.close()
cv2.destroyAllWindows()
if AUDIO_OK: pygame.mixer.quit()
if excel is not None: excel.close()
print("\n[DONE]")