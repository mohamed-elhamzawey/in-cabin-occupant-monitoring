"""
╔══════════════════════════════════════════════════════════════════════════╗
║   OMS + WEIGHT ESTIMATOR  (MERGED)                                        ║
║   Posture/behaviour alerts (YOLO11-pose)  +  Weight estimation (MediaPipe)║
╠══════════════════════════════════════════════════════════════════════════╣
║   WHAT THIS DOES                                                          ║
║   • YOLO11-pose  → COCO-17 keypoints  → posture/behaviour alerts          ║
║     (head turn, leaning, hands up, legs up, reaching, arms crossed, ...)  ║
║   • MediaPipe    → 33 landmarks       → live weight estimation            ║
║   • One annotated video + one Excel log (posture + weight) per run        ║
╠══════════════════════════════════════════════════════════════════════════╣
║   HOW TO USE                                                              ║
║   1. Set INPUT_PATH below to your video.                                  ║
║   2. Run the script.                                                      ║
║   3. When you see a NORMAL seated frame, press SPACE to set the baseline. ║
║      Posture alerts start immediately after that. Weight shows always.    ║
╠══════════════════════════════════════════════════════════════════════════╣
║   KEYS                                                                    ║
║     SPACE → set posture baseline on the current frame                     ║
║     M/F/C → force weight profile Male/Female/Child   A → auto profile     ║
║     D     → toggle debug overlay (numbers + weight measure lines)         ║
║     S     → manual autosave (Excel)                                       ║
║     Q     → save everything and quit                                      ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

# ============================================================
# 0. USER SETTINGS
# ============================================================

# ── Input video ────────────────────────────────────────────
# INPUT_MODE: "file" = one video,  "folder" = every video in a folder
INPUT_MODE = "file"
INPUT_PATH = "path/to/video.mp4"  # ← CHANGE THIS
START_AT_SECONDS = 0 # set to a number (e.g. 210) to skip the first N seconds of the video
# ── Output ─────────────────────────────────────────────────
BASE_FOLDER = "OMS_Weight_Results"

# Extra location to drop a copy of the final Excel sheet.
# Set to None to disable. The folder is created automatically.
EXCEL_DIR = "../data/oms_output"

# ── Working resolution (everything is  processed at this size) ──
# The posture baseline is captured at this resolution, so the rules stay
# self-consistent regardless of the value you pick here.
FRAME_WIDTH  = 960
FRAME_HEIGHT = 540

# ── Weight calibration ─────────────────────────────────────
# raw weight is multiplied by this. Tune against a known person:
#   CALIBRATION_FACTOR = real_weight / measured_weight
CALIBRATION_FACTOR = 1
# Force weight profile: "male" | "female" | "child" | None (auto)
FORCE_PROFILE = None

# ── Models ─────────────────────────────────────────────────
YOLO_POSE_MODEL = "yolo11n-pose.pt"     # downloaded automatically by ultralytics
YOLO_CONF = 0.12

# ── Keypoint confidence thresholds (posture) ───────────────
KP_CONF_LOW  = 0.05
KP_CONF      = 0.12
KP_CONF_HIP  = 0.14
KP_CONF_KNEE = 0.12

# ── Posture baseline mode ──────────────────────────────────
MANUAL_CALIBRATION = True            # SPACE sets the baseline
USE_AUTO_CALIBRATION_FALLBACK = False
CALIBRATION_SCAN_FRAMES = 350
CALIBRATION_FRAMES = 50
MIN_BASELINE_CANDIDATES = 25

# ── Driver/image direction mapping ─────────────────────────
DRIVER_RIGHT_IS_IMAGE_RIGHT = False
GLOVE_COMPARTMENT_IS_IMAGE_RIGHT = True

# ── Display / logging ──────────────────────────────────────
SHOW_DEBUG = False                   # toggle live with the 'D' key
SHOW_PERSON_BOX = True
SHOW_KEYPOINT_LABELS = False
SHOW_ANCHORS = True
MAX_ALERTS_ON_SCREEN = 7
AUTOSAVE_EVERY_N_FRAMES = 250
SAVE_CSV_FALLBACK = True


# ============================================================
#   IMPORTS
# ============================================================
import os
import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd

import mediapipe as mp
from ultralytics import YOLO


# ============================================================
#   MEDIAPIPE SETUP (weight estimation)
# ============================================================
_MP_VERSION = tuple(int(x) for x in mp.__version__.split(".")[:2])
_USE_TASKS  = _MP_VERSION >= (0, 10)
print(f"[INFO] mediapipe {mp.__version__}  →  using {'Tasks API' if _USE_TASKS else 'Solutions API'}")

if _USE_TASKS:
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
    import urllib.request

    # Use the FULL model (robust to dark IR / occlusion).
    _MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "pose_landmarker/pose_landmarker_full/float16/1/"
                  "pose_landmarker_full.task")
    # Store the model in a writable folder in the user's home dir.
    # This avoids the PermissionError that happens when the current working
    # directory is read-only (e.g. when launched from a system folder).
    _MODEL_DIR  = os.path.join(os.path.expanduser("~"), ".mediapipe_models")
    os.makedirs(_MODEL_DIR, exist_ok=True)
    _MODEL_PATH = os.path.join(_MODEL_DIR, "pose_landmarker_full.task")

    def _download_model():
        if not os.path.exists(_MODEL_PATH):
            print(f"[INFO] Downloading MediaPipe model → {_MODEL_PATH}")
            urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
            print("[INFO] Download complete")


# ============================================================
#   WEIGHT: LANDMARK WRAPPER + POSE ENGINE (MediaPipe)
# ============================================================
# MediaPipe 33-landmark indices (DIFFERENT from YOLO COCO-17 below).
MP_IDX = {
    "nose":  0,
    "l_ear": 7,  "r_ear":  8,
    "l_sho":11,  "r_sho": 12,
    "l_elb":13,  "r_elb": 14,
    "l_wri":15,  "r_wri": 16,
    "l_hip":23,  "r_hip": 24,
    "l_kne":25,  "r_kne": 26,
    "l_ank":27,  "r_ank": 28,
}
MP_VIS_THRESH = 0.55

MP_BONES = [
    ("l_sho","r_sho"),
    ("l_sho","l_elb"),("l_elb","l_wri"),
    ("r_sho","r_elb"),("r_elb","r_wri"),
    ("l_sho","l_hip"),("r_sho","r_hip"),
    ("l_hip","r_hip"),
    ("l_hip","l_kne"),("l_kne","l_ank"),
    ("r_hip","r_kne"),("r_kne","r_ank"),
    ("nose","l_sho"),("nose","r_sho"),
    ("l_ear","nose"),("r_ear","nose"),
]


class Landmark:
    __slots__ = ("x", "y", "visibility")
    def __init__(self, x, y, vis):
        self.x = x; self.y = y; self.visibility = vis


def _wrap_old(raw_lms) -> List[Landmark]:
    return [Landmark(lm.x, lm.y, lm.visibility) for lm in raw_lms]


def _wrap_new(pose_result) -> Optional[List[Landmark]]:
    if not pose_result.pose_landmarks:
        return None
    lms = pose_result.pose_landmarks[0]
    out = []
    for lm in lms:
        vis = getattr(lm, "visibility", getattr(lm, "presence", 1.0))
        out.append(Landmark(lm.x, lm.y, vis))
    return out


class PoseEngine:
    """MediaPipe Pose, version-safe (old solutions API / new Tasks API)."""
    def __init__(self):
        self._use_tasks = _USE_TASKS
        if self._use_tasks:
            _download_model()
            base_opts = mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH)
            opts = mp_vision.PoseLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.60,
                min_pose_presence_confidence=0.60,
                min_tracking_confidence=0.60,
            )
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
            self._frame_ts = 0
        else:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=2,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=0.60, min_tracking_confidence=0.60,
            )

    def detect(self, rgb_frame: np.ndarray) -> Optional[List[Landmark]]:
        if self._use_tasks:
            self._frame_ts += 33
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(mp_image, self._frame_ts)
            return _wrap_new(result)
        else:
            result = self._pose.process(rgb_frame)
            if result.pose_landmarks:
                return _wrap_old(result.pose_landmarks.landmark)
            return None

    def close(self):
        if self._use_tasks:
            self._landmarker.close()
        else:
            self._pose.close()


# ============================================================
#   WEIGHT: PROFILES + ESTIMATION
# ============================================================
@dataclass
class Profile:
    key: str
    name: str
    color: Tuple[int, int, int]
    density: float
    avg_height_cm: float
    head_height_cm: float
    shoulder_width_cm: float
    hip_width_cm: float
    torso_depth_r: float = 0.62
    arm_depth_r: float = 0.85
    leg_depth_r: float = 0.80
    weight_min: float = 40.0
    weight_max: float = 180.0
    seg_frac: Dict[str, float] = field(default_factory=dict)


PROFILES: Dict[str, Profile] = {
    "male": Profile(
        key="male", name="Adult Male", color=(220, 150, 50),
        density=1.280, avg_height_cm=176.0, head_height_cm=23.0,
        shoulder_width_cm=39.5, hip_width_cm=32.5,
        torso_depth_r=0.66, arm_depth_r=0.78, leg_depth_r=0.74,
        weight_min=50.0, weight_max=200.0),
    "female": Profile(
        key="female", name="Adult Female", color=(210, 90, 200),
        density=1.100, avg_height_cm=163.0, head_height_cm=22.0,
        shoulder_width_cm=33.5, hip_width_cm=34.5,
        torso_depth_r=0.66, arm_depth_r=0.78, leg_depth_r=0.74,
        weight_min=35.0, weight_max=150.0),
    "child": Profile(
        key="child", name="Child (<15 yr)", color=(50, 210, 255),
        density=0.990, avg_height_cm=140.0, head_height_cm=21.0,
        shoulder_width_cm=28.5, hip_width_cm=24.0,
        torso_depth_r=0.58, arm_depth_r=0.80, leg_depth_r=0.76,
        weight_min=10.0, weight_max=75.0),
}


def _d2(a, b):
    return math.hypot(b[0]-a[0], b[1]-a[1])

def _mid(a, b):
    return ((a[0]+b[0])*0.5, (a[1]+b[1])*0.5)

def _ell_L(r1, r2, h):
    return math.pi * r1 * r2 * h / 1000.0

def _sph_L(r):
    return (4.0/3.0) * math.pi * r**3 / 1000.0

def bmi_label(bmi):
    if bmi < 16:   return "Severely Underweight"
    if bmi < 18.5: return "Underweight"
    if bmi < 25:   return "Normal Weight"
    if bmi < 30:   return "Overweight"
    if bmi < 35:   return "Obese I"
    return "Obese II+"

def ema(prev, new, alpha=0.20):
    return alpha*new + (1.0-alpha)*prev


@dataclass
class EstResult:
    profile: str
    weight_kg: float
    weight_lo: float
    weight_hi: float
    bmi: float
    bmi_label: str
    height_cm: float
    volume_L: float
    scale_cm_px: float
    confidence: float
    meas_cm: Dict[str, float]


def estimate_weight(lms: List[Landmark], H, W, profile_key="male") -> Optional[EstResult]:
    prof = PROFILES[profile_key]

    def px(name):
        lm = lms[MP_IDX[name]]
        if lm.visibility < MP_VIS_THRESH:
            return None
        return (lm.x*W, lm.y*H)

    nose = px("nose")
    l_ear = px("l_ear"); r_ear = px("r_ear")
    l_sho = px("l_sho"); r_sho = px("r_sho")
    l_elb = px("l_elb"); r_elb = px("r_elb")
    l_wri = px("l_wri"); r_wri = px("r_wri")
    l_hip = px("l_hip"); r_hip = px("r_hip")
    l_kne = px("l_kne"); r_kne = px("r_kne")
    l_ank = px("l_ank"); r_ank = px("r_ank")

    if not (nose and l_sho and r_sho):
        return None

    conf = 1.0
    meas = {}
    meas["sw"] = _d2(l_sho, r_sho)

    if l_hip and r_hip:
        meas["hw"] = _d2(l_hip, r_hip)
    else:
        meas["hw"] = meas["sw"] * (prof.hip_width_cm / prof.shoulder_width_cm); conf -= 0.12

    m_sho = _mid(l_sho, r_sho)
    if l_hip and r_hip:
        meas["torso_h"] = _d2(m_sho, _mid(l_hip, r_hip))
    else:
        meas["torso_h"] = meas["sw"] * 1.40; conf -= 0.10

    if l_ear and r_ear:
        meas["head_h"] = _d2(l_ear, r_ear) / 0.70
    elif nose:
        meas["head_h"] = _d2(nose, m_sho) * 1.35; conf -= 0.06
    else:
        meas["head_h"] = meas["sw"] * 0.55; conf -= 0.12

    def avg_pair(a, b, fb):
        vals = [v for v in [a, b] if v is not None]
        return sum(vals)/len(vals) if vals else fb

    meas["ua"] = avg_pair(_d2(l_sho,l_elb) if l_elb else None,
                          _d2(r_sho,r_elb) if r_elb else None, meas["sw"]*0.70)
    meas["fa"] = avg_pair(_d2(l_elb,l_wri) if (l_elb and l_wri) else None,
                          _d2(r_elb,r_wri) if (r_elb and r_wri) else None, meas["sw"]*0.58)
    meas["ul"] = avg_pair(_d2(l_hip,l_kne) if (l_hip and l_kne) else None,
                          _d2(r_hip,r_kne) if (r_hip and r_kne) else None, meas["sw"]*1.00)
    meas["ll"] = avg_pair(_d2(l_kne,l_ank) if (l_kne and l_ank) else None,
                          _d2(r_kne,r_ank) if (r_kne and r_ank) else None, meas["sw"]*0.95)

    if l_ank and r_ank:
        meas["total_h"] = _d2(nose, _mid(l_ank, r_ank))
    else:
        meas["total_h"] = (meas["head_h"]+meas["torso_h"]+meas["ul"]+meas["ll"])*1.06; conf -= 0.08

    scale_shoulder = prof.shoulder_width_cm / max(meas["sw"], 1.0)
    scale_head     = prof.head_height_cm    / max(meas["head_h"], 1.0)
    head_ok = (0.05 < scale_head < 0.55) and (meas.get("head_h", 0) > 20)
    scale = (0.40*scale_shoulder + 0.60*scale_head) if head_ok else scale_shoulder

    cm = {k: v*scale for k, v in meas.items()}
    def clamp(v, lo, hi): return max(lo, min(hi, v))
    sw    = clamp(cm["sw"],      24, 58)
    hw    = clamp(cm["hw"],      18, 65)
    torso = clamp(cm["torso_h"], 28, 82)
    ua    = clamp(cm["ua"],      18, 52)
    fa    = clamp(cm["fa"],      14, 42)
    ul    = clamp(cm["ul"],      22, 62)
    ll    = clamp(cm["ll"],      18, 56)
    h_est = clamp(cm["total_h"], 120, 220)

    v_head = _sph_L(prof.head_height_cm / 2.0)
    r1_t = sw/2.0
    v_torso = _ell_L(r1_t, r1_t*prof.torso_depth_r, torso)
    r_a = 3.5 if profile_key != "child" else 2.5
    v_arms = 2.0*(_ell_L(r_a, r_a*prof.arm_depth_r, ua) +
                  _ell_L(r_a*0.85, r_a*0.85*prof.arm_depth_r, fa))
    r1_th = hw/4.0; r1_ll = r1_th*0.70
    v_legs = 2.0*(_ell_L(r1_th, r1_th*prof.leg_depth_r, ul) +
                  _ell_L(r1_ll, r1_ll*prof.leg_depth_r, ll))
    v_total = v_head + v_torso + v_arms + v_legs

    raw = v_total * prof.density * CALIBRATION_FACTOR
    w_kg = float(np.clip(raw, prof.weight_min, prof.weight_max))
    bmi = w_kg / (h_est/100.0)**2

    return EstResult(
        profile=profile_key, weight_kg=w_kg,
        weight_lo=w_kg*0.90, weight_hi=w_kg*1.10,
        bmi=bmi, bmi_label=bmi_label(bmi),
        height_cm=h_est, volume_L=v_total, scale_cm_px=scale,
        confidence=float(np.clip(conf, 0.25, 1.0)),
        meas_cm={"shoulder_w": sw, "hip_w": hw, "torso_h": torso},
    )


class WeightTracker:
    def __init__(self, alpha=0.18):
        self.alpha = alpha; self._v = None
    def update(self, raw):
        self._v = raw if self._v is None else ema(self._v, raw, self.alpha)
        return self._v
    def reset(self):
        self._v = None


class GenderClassifier:
    """Profile (male/female/child) from MediaPipe landmarks. Used only for the
    weight density model; the on-screen label is generic ('OCCUPANT')."""
    def __init__(self, decay=0.88):
        self._votes = {"male": 0.0, "female": 0.0, "child": 0.0}
        self._decay = decay

    def classify(self, lms, H, W):
        if lms is None:
            return max(self._votes, key=self._votes.get)
        def px(name):
            lm = lms[MP_IDX[name]]
            return (lm.x*W, lm.y*H) if lm.visibility >= MP_VIS_THRESH else None
        nose = px("nose")
        l_sho = px("l_sho"); r_sho = px("r_sho")
        l_hip = px("l_hip"); r_hip = px("r_hip")
        l_ear = px("l_ear"); r_ear = px("r_ear")
        l_ank = px("l_ank"); r_ank = px("r_ank")
        if not (l_sho and r_sho):
            return max(self._votes, key=self._votes.get)
        sw = _d2(l_sho, r_sho)

        shr_vote = None
        if l_hip and r_hip:
            shr = sw / max(_d2(l_hip, r_hip), 1.0)
            shr_vote = "male" if shr >= 1.20 else ("female" if shr <= 1.05 else "male")
        size_vote = None
        if nose and l_ank and r_ank:
            total_h = _d2(nose, ((l_ank[0]+r_ank[0])/2, (l_ank[1]+r_ank[1])/2))
            f = sw / max(total_h, 1.0)
            size_vote = "child" if f < 0.15 else ("male" if f >= 0.21 else "female")
        head_vote = None
        if l_ear and r_ear:
            hf = _d2(l_ear, r_ear) / max(sw, 1.0)
            head_vote = "child" if hf > 0.68 else ("male" if hf < 0.45 else "female")

        for k in self._votes:
            self._votes[k] *= self._decay
        weights = {"shr": 2.5, "size": 2.0, "head": 1.5}
        for sig, vote in [("shr", shr_vote), ("size", size_vote), ("head", head_vote)]:
            if vote:
                self._votes[vote] += weights[sig]
        return max(self._votes, key=self._votes.get)

    def reset(self):
        self._votes = {"male": 0.0, "female": 0.0, "child": 0.0}


# ============================================================
#   WEIGHT: PANEL RENDERING
# ============================================================
FT  = cv2.FONT_HERSHEY_DUPLEX
FTM = cv2.FONT_HERSHEY_PLAIN
C_W = (255,255,255); C_K = (0,0,0); C_MUT = (110,118,145)


def _rr(img, x1, y1, x2, y2, r=8, col=(30,30,30), alpha=1.0):
    ov = img.copy()
    cv2.rectangle(ov, (x1+r, y1), (x2-r, y2), col, -1)
    cv2.rectangle(ov, (x1, y1+r), (x2, y2-r), col, -1)
    for cx, cy, a1, a2 in [(x1+r,y1+r,180,270),(x2-r,y1+r,270,360),
                           (x1+r,y2-r,90,180),(x2-r,y2-r,0,90)]:
        cv2.ellipse(ov, (cx, cy), (r, r), 0, a1, a2, col, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)


def _t(img, text, org, font=FTM, scale=1.0, col=C_W, thick=1, shadow=True):
    if shadow:
        cv2.putText(img, text, (org[0]+1, org[1]+1), font, scale, C_K, thick+1, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, col, thick, cv2.LINE_AA)


def draw_weight_panel(frame, res: EstResult, bbox):
    """Compact weight panel (bottom-right). Gender + height intentionally hidden."""
    H, W = frame.shape[:2]
    col = PROFILES[res.profile].color
    PW, PH = 180, 155
    MARGIN = 10
    px_ = W - PW - MARGIN
    py_ = H - PH - 34

    _rr(frame, px_, py_, px_+PW, py_+PH, r=8, col=(14,18,28), alpha=0.72)
    _rr(frame, px_, py_, px_+PW, py_+22, r=8, col=col, alpha=0.88)
    _t(frame, "OCCUPANT", (px_+6, py_+15), FTM, 0.8, C_K, 1, False)
    _t(frame, f"{int(res.confidence*100)}%", (px_+PW-34, py_+15), FTM, 0.8, C_K, 1, False)

    w_str = f"{res.weight_kg:.1f}"
    _t(frame, w_str, (px_+6, py_+58), FT, 1.5, col, 2)
    _t(frame, "kg", (px_+6+len(w_str)*20, py_+54), FTM, 1.0, C_MUT)
    _t(frame, f"{res.weight_kg*2.205:.0f} lb | {res.weight_lo:.0f}-{res.weight_hi:.0f}kg",
       (px_+6, py_+74), FTM, 0.7, C_MUT)
    cv2.line(frame, (px_+6, py_+82), (px_+PW-6, py_+82), (45,50,65), 1)

    rows = [("BMI", f"{res.bmi:.1f} {res.bmi_label[:9]}"),
            ("ShW", f"{res.meas_cm['shoulder_w']:.1f}cm"),
            ("Scl", f"{res.scale_cm_px:.3f}")]
    for i, (lbl, val) in enumerate(rows):
        ry = py_+98 + i*16
        _t(frame, lbl, (px_+6, ry), FTM, 0.8, C_MUT, 1, False)
        _t(frame, val, (px_+48, ry), FTM, 0.8, C_W, 1, False)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)


def draw_weight_measure_lines(frame, lms, H, W, res: EstResult):
    """Debug only: SW/HW/TH lines drawn from MediaPipe landmarks."""
    def px(name):
        lm = lms[MP_IDX[name]]
        return (int(lm.x*W), int(lm.y*H)) if lm.visibility >= MP_VIS_THRESH else None
    def dline(p1, p2, col, lbl, val):
        if not (p1 and p2): return
        cv2.line(frame, p1, p2, col, 1, cv2.LINE_AA)
        mx, my = (p1[0]+p2[0])//2, (p1[1]+p2[1])//2
        _t(frame, f"{lbl}={val:.1f}cm", (mx+4, my-6), FTM, 0.85, col)
    dline(px("l_sho"), px("r_sho"), (60,60,230), "SW", res.meas_cm["shoulder_w"])
    dline(px("l_hip"), px("r_hip"), (50,210,240), "HW", res.meas_cm["hip_w"])


# ============================================================
#   POSTURE: COCO KEYPOINTS + SCENARIOS  (from OMS V2.8)
# ============================================================
SCENARIOS = [
    "Normal",
    "Arms Crossed", "Face Covered",
    "Head Turn Left", "Head Turn Right", "Head Down",
    "Leaning Forward (Pitch)", "Leaning Left", "Leaning Right",
    "Torso Shift Left", "Torso Shift Right", "Torso Roll Left", "Torso Roll Right",
    "Left Hand Up", "Right Hand Up", "Both Hands Up",
    "Left Leg Up", "Right Leg Up", "Both Legs Up",
    "Reaching Backseat", "Reaching Glove Compartment",
]

KP_NAMES = {
    0: "nose", 1: "L_eye", 2: "R_eye", 3: "L_ear", 4: "R_ear",
    5: "L_shoulder", 6: "R_shoulder", 7: "L_elbow", 8: "R_elbow",
    9: "L_wrist", 10: "R_wrist", 11: "L_hip", 12: "R_hip",
    13: "L_knee", 14: "R_knee", 15: "L_ankle", 16: "R_ankle",
}

SKELETON_CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
]


def safe_filename(name):
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")
    return name

def valid_point(kp, conf, idx, min_conf=KP_CONF):
    if idx >= len(kp):
        return False
    x, y = kp[idx]; c = conf[idx]
    if c < min_conf: return False
    if x <= 1 and y <= 1: return False
    return True

def get_point(kp, idx):
    return np.array(kp[idx], dtype=float)

def distance(p1, p2):
    return float(np.linalg.norm(p1 - p2))

def midpoint(p1, p2):
    return (p1 + p2) / 2.0

def angle_degrees(p1, p2):
    return math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))

def safe_ratio(value, reference, default=0.0):
    if reference is None or abs(reference) < 1e-6:
        return default
    return value / reference

def normalize_angle_delta(current, baseline):
    if current is None or baseline is None:
        return None
    d = current - baseline
    while d > 180: d -= 360
    while d < -180: d += 360
    return d

def image_dx_to_driver_dx(dx):
    return dx if DRIVER_RIGHT_IS_IMAGE_RIGHT else -dx


def get_largest_person_index(result):
    if result.boxes is None or len(result.boxes) == 0:
        return 0
    boxes = result.boxes.xyxy.cpu().numpy()
    areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
    return int(np.argmax(areas))


def get_body_reference(kp, conf, frame_height):
    refs = {
        "valid": False, "shoulder_center": None, "hip_center": None,
        "chest_center": None, "torso_anchor": None,
        "shoulder_width": 90.0, "hip_width": 80.0, "torso_height": 140.0,
        "shoulder_angle": None, "hip_angle": None, "torso_shift_norm": None,
        "hips_visible": False, "anchor_quality": "none",
    }
    if not (valid_point(kp, conf, 5, 0.08) and valid_point(kp, conf, 6, 0.08)):
        return refs
    ls = get_point(kp, 5); rs = get_point(kp, 6)
    shoulder_center = midpoint(ls, rs)
    shoulder_width = max(distance(ls, rs), 50.0)
    refs.update(valid=True, shoulder_center=shoulder_center,
                shoulder_width=shoulder_width, shoulder_angle=angle_degrees(ls, rs))

    has_lh = valid_point(kp, conf, 11, KP_CONF_HIP)
    has_rh = valid_point(kp, conf, 12, KP_CONF_HIP)
    use_real_hips = False
    if has_lh and has_rh:
        lh = get_point(kp, 11); rh = get_point(kp, 12)
        hip_center = midpoint(lh, rh); hip_width = distance(lh, rh)
        torso_height = abs(hip_center[1] - shoulder_center[1])
        if (hip_center[1] > shoulder_center[1] + 0.35*shoulder_width
                and hip_center[1] < frame_height - 30
                and 0.30*shoulder_width < hip_width < 2.00*shoulder_width
                and 0.55*shoulder_width < torso_height < 2.70*shoulder_width):
            use_real_hips = True

    if use_real_hips:
        lh = get_point(kp, 11); rh = get_point(kp, 12)
        hip_center = midpoint(lh, rh)
        hip_width = max(distance(lh, rh), 40.0)
        torso_height = max(abs(hip_center[1]-shoulder_center[1]), 70.0)
        refs.update(
            hip_center=hip_center, hip_width=hip_width, torso_height=torso_height,
            hip_angle=angle_degrees(lh, rh),
            chest_center=shoulder_center + 0.35*(hip_center-shoulder_center),
            torso_anchor=shoulder_center + 0.50*(hip_center-shoulder_center),
            torso_shift_norm=safe_ratio(shoulder_center[0]-hip_center[0], shoulder_width),
            hips_visible=True, anchor_quality="shoulders+hips")
    else:
        refs.update(
            chest_center=np.array([shoulder_center[0], shoulder_center[1]+0.35*shoulder_width]),
            torso_anchor=np.array([shoulder_center[0], shoulder_center[1]+0.65*shoulder_width]),
            torso_height=1.45*shoulder_width, hips_visible=False,
            anchor_quality="shoulders_only")
    return refs


# ── Baseline ────────────────────────────────────────────────
def create_empty_baseline():
    return {
        "samples": [], "ready": False, "selected_samples": 0,
        "candidate_count": 0, "finalized_at_frame": None,
        "shoulder_width": None, "torso_height": None, "shoulder_angle": None,
        "hip_angle": None, "torso_shift_norm": None, "head_dx_norm": None,
        "nose_to_chest_y": None, "chest_y": None, "chest_x": None,
        "face_dx_norm": None,
        "left_knee_y_rel_hip": None, "right_knee_y_rel_hip": None,
        "left_knee_x_rel_hip": None, "right_knee_x_rel_hip": None,
        "manual": False, "baseline_kp_xy": None, "baseline_kp_conf": None,
    }


def make_baseline_sample_from_frame(kp, conf, frame_height, frame_idx, source="manual"):
    refs = get_body_reference(kp, conf, frame_height)
    if not refs["valid"] or not valid_point(kp, conf, 0, 0.08):
        return None, refs
    nose = get_point(kp, 0)
    chest = refs["chest_center"]
    shoulder_center = refs["shoulder_center"]
    shoulder_width = refs["shoulder_width"]
    face_points = [get_point(kp, i) for i in [0, 1, 2] if valid_point(kp, conf, i, KP_CONF_LOW)]
    face_center = np.mean(face_points, axis=0) if face_points else nose
    sample = {
        "frame_idx": frame_idx, "source": source,
        "shoulder_width": refs["shoulder_width"], "torso_height": refs["torso_height"],
        "shoulder_angle": refs["shoulder_angle"], "hip_angle": refs["hip_angle"],
        "torso_shift_norm": refs["torso_shift_norm"],
        "head_dx_norm": safe_ratio(nose[0]-shoulder_center[0], shoulder_width),
        "face_dx_norm": safe_ratio(face_center[0]-shoulder_center[0], shoulder_width),
        "nose_to_chest_y": chest[1]-nose[1], "chest_y": chest[1], "chest_x": chest[0],
        "hips_visible": refs["hips_visible"],
    }
    if refs["hips_visible"]:
        th = refs["torso_height"]
        if valid_point(kp, conf, 11, KP_CONF_HIP) and valid_point(kp, conf, 13, KP_CONF_KNEE):
            lh = get_point(kp, 11); lk = get_point(kp, 13)
            sample["left_knee_y_rel_hip"] = safe_ratio(lk[1]-lh[1], th)
            sample["left_knee_x_rel_hip"] = safe_ratio(lk[0]-lh[0], shoulder_width)
        if valid_point(kp, conf, 12, KP_CONF_HIP) and valid_point(kp, conf, 14, KP_CONF_KNEE):
            rh = get_point(kp, 12); rk = get_point(kp, 14)
            sample["right_knee_y_rel_hip"] = safe_ratio(rk[1]-rh[1], th)
            sample["right_knee_x_rel_hip"] = safe_ratio(rk[0]-rh[0], shoulder_width)
    return sample, refs


def set_manual_baseline_from_frame(kp, conf, baseline, frame_height, frame_idx):
    sample, refs = make_baseline_sample_from_frame(kp, conf, frame_height, frame_idx, "manual_space_key")
    if sample is None:
        print("[WARNING] Manual baseline failed: shoulders/nose unreliable in this frame.")
        return baseline, False
    baseline["samples"] = [sample]
    baseline.update(ready=True, selected_samples=1, candidate_count=1,
                    finalized_at_frame=frame_idx, manual=True,
                    baseline_kp_xy=np.array(kp, dtype=float).copy(),
                    baseline_kp_conf=np.array(conf, dtype=float).copy())
    for key in ["shoulder_width", "torso_height", "shoulder_angle", "hip_angle",
                "torso_shift_norm", "head_dx_norm", "face_dx_norm", "nose_to_chest_y",
                "chest_y", "chest_x", "left_knee_y_rel_hip", "right_knee_y_rel_hip",
                "left_knee_x_rel_hip", "right_knee_x_rel_hip"]:
        baseline[key] = sample.get(key)
    print(f"[INFO] Manual baseline set at frame {frame_idx}. Posture alerts start now.")
    return baseline, True


# ── Feature extraction ──────────────────────────────────────
def extract_features(kp, conf, baseline, frame_height):
    refs = get_body_reference(kp, conf, frame_height)
    f = {k: None for k in [
        "shoulder_angle_delta", "hip_angle_delta", "torso_shift_delta",
        "driver_torso_shift_delta", "head_dx_norm", "head_dx_delta",
        "driver_head_dx_delta", "nose_to_chest_y", "nose_to_chest_vs_baseline",
        "chest_y_delta_norm", "torso_height_vs_baseline", "shoulder_width_vs_baseline",
        "left_wrist_y_rel_shoulder", "right_wrist_y_rel_shoulder",
        "left_wrist_x_rel_chest", "right_wrist_x_rel_chest",
        "left_elbow_y_rel_chest", "right_elbow_y_rel_chest",
        "left_wrist_face_dist_norm", "right_wrist_face_dist_norm",
        "left_wrist_chest_dist_norm", "right_wrist_chest_dist_norm",
        "wrist_distance_norm", "left_knee_y_rel_hip", "right_knee_y_rel_hip",
        "left_knee_x_rel_hip", "right_knee_x_rel_hip",
        "left_knee_y_delta_from_baseline", "right_knee_y_delta_from_baseline",
        "left_knee_x_delta_from_baseline", "right_knee_x_delta_from_baseline"]}
    f.update(valid=refs["valid"], baseline_ready=baseline["ready"],
             anchor_quality=refs["anchor_quality"], hips_visible=refs["hips_visible"],
             shoulder_width=refs["shoulder_width"], torso_height=refs["torso_height"],
             shoulder_angle=refs["shoulder_angle"], hip_angle=refs["hip_angle"],
             torso_shift_norm=refs["torso_shift_norm"])
    for k in ["has_nose","has_left_eye","has_right_eye","has_left_ear","has_right_ear",
              "has_left_wrist","has_right_wrist","has_left_elbow","has_right_elbow",
              "has_left_shoulder","has_right_shoulder","has_left_hip","has_right_hip",
              "has_left_knee","has_right_knee"]:
        f[k] = False

    if not refs["valid"]:
        return f, refs

    shoulder_center = refs["shoulder_center"]
    chest_center = refs["chest_center"]
    shoulder_width = refs["shoulder_width"]
    torso_height = refs["torso_height"]

    f["has_nose"] = valid_point(kp, conf, 0, KP_CONF)
    f["has_left_eye"] = valid_point(kp, conf, 1, KP_CONF)
    f["has_right_eye"] = valid_point(kp, conf, 2, KP_CONF)
    f["has_left_ear"] = valid_point(kp, conf, 3, KP_CONF)
    f["has_right_ear"] = valid_point(kp, conf, 4, KP_CONF)
    f["has_left_shoulder"] = valid_point(kp, conf, 5, KP_CONF)
    f["has_right_shoulder"] = valid_point(kp, conf, 6, KP_CONF)
    f["has_left_elbow"] = valid_point(kp, conf, 7, KP_CONF)
    f["has_right_elbow"] = valid_point(kp, conf, 8, KP_CONF)
    f["has_left_wrist"] = valid_point(kp, conf, 9, KP_CONF)
    f["has_right_wrist"] = valid_point(kp, conf, 10, KP_CONF)
    f["has_left_hip"] = valid_point(kp, conf, 11, KP_CONF_HIP)
    f["has_right_hip"] = valid_point(kp, conf, 12, KP_CONF_HIP)
    f["has_left_knee"] = valid_point(kp, conf, 13, KP_CONF_KNEE)
    f["has_right_knee"] = valid_point(kp, conf, 14, KP_CONF_KNEE)

    if baseline["ready"]:
        f["shoulder_angle_delta"] = normalize_angle_delta(refs["shoulder_angle"], baseline["shoulder_angle"])
        f["hip_angle_delta"] = normalize_angle_delta(refs["hip_angle"], baseline["hip_angle"])
        if refs["torso_shift_norm"] is not None and baseline["torso_shift_norm"] is not None:
            f["torso_shift_delta"] = refs["torso_shift_norm"] - baseline["torso_shift_norm"]
            f["driver_torso_shift_delta"] = image_dx_to_driver_dx(f["torso_shift_delta"])
        f["shoulder_width_vs_baseline"] = safe_ratio(refs["shoulder_width"], baseline["shoulder_width"], 1.0)
        f["torso_height_vs_baseline"] = safe_ratio(refs["torso_height"], baseline["torso_height"], 1.0)
        f["chest_y_delta_norm"] = safe_ratio(chest_center[1]-baseline["chest_y"], shoulder_width)

    if f["has_nose"]:
        nose = get_point(kp, 0)
        f["head_dx_norm"] = safe_ratio(nose[0]-shoulder_center[0], shoulder_width)
        f["nose_to_chest_y"] = chest_center[1]-nose[1]
        if baseline["ready"]:
            f["head_dx_delta"] = f["head_dx_norm"] - baseline["head_dx_norm"]
            f["driver_head_dx_delta"] = image_dx_to_driver_dx(f["head_dx_delta"])
            f["nose_to_chest_vs_baseline"] = safe_ratio(f["nose_to_chest_y"], baseline["nose_to_chest_y"], 1.0)

    if f["has_left_wrist"]:
        lw = get_point(kp, 9)
        f["left_wrist_x_rel_chest"] = safe_ratio(lw[0]-chest_center[0], shoulder_width)
        f["left_wrist_chest_dist_norm"] = safe_ratio(distance(lw, chest_center), shoulder_width)
        if f["has_left_shoulder"]:
            f["left_wrist_y_rel_shoulder"] = safe_ratio(lw[1]-get_point(kp,5)[1], shoulder_width)
    if f["has_right_wrist"]:
        rw = get_point(kp, 10)
        f["right_wrist_x_rel_chest"] = safe_ratio(rw[0]-chest_center[0], shoulder_width)
        f["right_wrist_chest_dist_norm"] = safe_ratio(distance(rw, chest_center), shoulder_width)
        if f["has_right_shoulder"]:
            f["right_wrist_y_rel_shoulder"] = safe_ratio(rw[1]-get_point(kp,6)[1], shoulder_width)
    if f["has_left_elbow"]:
        f["left_elbow_y_rel_chest"] = safe_ratio(get_point(kp,7)[1]-chest_center[1], shoulder_width)
    if f["has_right_elbow"]:
        f["right_elbow_y_rel_chest"] = safe_ratio(get_point(kp,8)[1]-chest_center[1], shoulder_width)
    if f["has_left_wrist"] and f["has_right_wrist"]:
        f["wrist_distance_norm"] = safe_ratio(distance(get_point(kp,9), get_point(kp,10)), shoulder_width)

    face_points = [get_point(kp, i) for i in [0,1,2,3,4] if valid_point(kp, conf, i, KP_CONF)]
    if face_points:
        face_center = np.mean(face_points, axis=0)
        if f["has_left_wrist"]:
            f["left_wrist_face_dist_norm"] = safe_ratio(distance(get_point(kp,9), face_center), shoulder_width)
        if f["has_right_wrist"]:
            f["right_wrist_face_dist_norm"] = safe_ratio(distance(get_point(kp,10), face_center), shoulder_width)

    knee_scale_y = baseline.get("torso_height") if baseline.get("ready") else torso_height
    knee_scale_x = baseline.get("shoulder_width") if baseline.get("ready") else shoulder_width
    if refs["hips_visible"]:
        if f["has_left_hip"] and f["has_left_knee"]:
            lh = get_point(kp, 11); lk = get_point(kp, 13)
            f["left_knee_y_rel_hip"] = safe_ratio(lk[1]-lh[1], knee_scale_y)
            f["left_knee_x_rel_hip"] = safe_ratio(lk[0]-lh[0], knee_scale_x)
            if baseline["ready"] and baseline.get("left_knee_y_rel_hip") is not None:
                f["left_knee_y_delta_from_baseline"] = f["left_knee_y_rel_hip"] - baseline["left_knee_y_rel_hip"]
            if baseline["ready"] and baseline.get("left_knee_x_rel_hip") is not None:
                f["left_knee_x_delta_from_baseline"] = f["left_knee_x_rel_hip"] - baseline["left_knee_x_rel_hip"]
        if f["has_right_hip"] and f["has_right_knee"]:
            rh = get_point(kp, 12); rk = get_point(kp, 14)
            f["right_knee_y_rel_hip"] = safe_ratio(rk[1]-rh[1], knee_scale_y)
            f["right_knee_x_rel_hip"] = safe_ratio(rk[0]-rh[0], knee_scale_x)
            if baseline["ready"] and baseline.get("right_knee_y_rel_hip") is not None:
                f["right_knee_y_delta_from_baseline"] = f["right_knee_y_rel_hip"] - baseline["right_knee_y_rel_hip"]
            if baseline["ready"] and baseline.get("right_knee_x_rel_hip") is not None:
                f["right_knee_x_delta_from_baseline"] = f["right_knee_x_rel_hip"] - baseline["right_knee_x_rel_hip"]
    return f, refs


# ── Rules ────────────────────────────────────────────────────
def rule_hand_up(f):
    lv = f["has_left_wrist"] and f["has_left_elbow"] and f["has_left_shoulder"]
    rv = f["has_right_wrist"] and f["has_right_elbow"] and f["has_right_shoulder"]
    lu = ru = False
    if lv:
        lu = bool((f["left_wrist_y_rel_shoulder"] is not None and f["left_wrist_y_rel_shoulder"] < -0.18)
                  and (f["left_elbow_y_rel_chest"] is not None and f["left_elbow_y_rel_chest"] < 0.45))
    if rv:
        ru = bool((f["right_wrist_y_rel_shoulder"] is not None and f["right_wrist_y_rel_shoulder"] < -0.18)
                  and (f["right_elbow_y_rel_chest"] is not None and f["right_elbow_y_rel_chest"] < 0.45))
    return lu, ru, bool(lv and rv and lu and ru)

def rule_face_covered(f):
    lc = f["left_wrist_face_dist_norm"] is not None and f["left_wrist_face_dist_norm"] < 0.55
    rc = f["right_wrist_face_dist_norm"] is not None and f["right_wrist_face_dist_norm"] < 0.55
    return bool(lc or rc)

def rule_head_turn(f):
    if not f["baseline_ready"]:
        return False, False
    dx = f["driver_head_dx_delta"]
    if dx is None:
        return False, False
    return (dx < -0.30), (dx > 0.30)

def rule_head_down(f):
    if not f["baseline_ready"]:
        return False
    return bool(f["nose_to_chest_vs_baseline"] is not None and f["nose_to_chest_vs_baseline"] < 0.62)

def rule_torso_and_leaning(f):
    sl = sr = ll = lr = rl = rr = fwd = False
    if not f["baseline_ready"]:
        return sl, sr, ll, lr, rl, rr, fwd
    d = f["driver_torso_shift_delta"]
    if f["hips_visible"] and d is not None:
        if d > 0.20: sr = True
        if d < -0.20: sl = True
        if d > 0.30: lr = True
        if d < -0.30: ll = True
    head_drop = f["nose_to_chest_vs_baseline"] is not None and f["nose_to_chest_vs_baseline"] < 0.58
    shoulder_grow = f["shoulder_width_vs_baseline"] is not None and f["shoulder_width_vs_baseline"] > 1.25
    torso_compress = f["torso_height_vs_baseline"] is not None and f["torso_height_vs_baseline"] < 0.72
    chest_up = f["chest_y_delta_norm"] is not None and f["chest_y_delta_norm"] < -0.25
    if f["hips_visible"]:
        fwd = bool(head_drop or shoulder_grow or torso_compress or chest_up)
    else:
        fwd = bool((head_drop and shoulder_grow) or (head_drop and chest_up))
    s = f["shoulder_angle_delta"]
    if f["hips_visible"] and s is not None:
        if s > 16: rr = True
        if s < -16: rl = True
    return sl, sr, ll, lr, rl, rr, fwd

def rule_arms_crossed(kp, f, refs):
    need = ["has_left_wrist","has_right_wrist","has_left_elbow","has_right_elbow",
            "has_left_shoulder","has_right_shoulder"]
    if not all(f[k] for k in need):
        return False
    shoulder_center = refs["shoulder_center"]; chest_center = refs["chest_center"]
    shoulder_width = refs["shoulder_width"]; hip_center = refs["hip_center"]
    lw = get_point(kp,9); rw = get_point(kp,10); le = get_point(kp,7); re = get_point(kp,8)
    upper = shoulder_center[1] - 0.20*shoulder_width
    lower = chest_center[1] + 0.95*shoulder_width
    wrists_in = upper < lw[1] < lower and upper < rw[1] < lower
    elbows_in = (upper < le[1] < lower+0.45*shoulder_width and upper < re[1] < lower+0.45*shoulder_width)
    not_lap = True
    if hip_center is not None:
        lap = hip_center[1] - 0.10*shoulder_width
        not_lap = lw[1] < lap and rw[1] < lap
    close = f["wrist_distance_norm"] is not None and f["wrist_distance_norm"] < 0.85
    cross = (lw[0] > chest_center[0]-0.05*shoulder_width) and (rw[0] < chest_center[0]+0.05*shoulder_width)
    lf_in = lw[0] > le[0]-0.15*shoulder_width
    rf_in = rw[0] < re[0]+0.15*shoulder_width
    return bool(wrists_in and elbows_in and not_lap and (close or cross) and lf_in and rf_in)

def rule_leg_up(f):
    if not f["hips_visible"] or not f["baseline_ready"]:
        return False, False, False
    UP = -0.22; MIN_DY = -1.10; MAX_DY = 0.80
    def up(side):
        if not (f.get(f"has_{side}_hip") and f.get(f"has_{side}_knee")):
            return False
        dy = f.get(f"{side}_knee_y_delta_from_baseline")
        cur = f.get(f"{side}_knee_y_rel_hip")
        if dy is None or cur is None: return False
        if dy < MIN_DY or dy > MAX_DY: return False
        if cur < -0.35 or cur > 1.55: return False
        return dy < UP
    lu = up("left"); ru = up("right")
    if lu and ru:
        ldy = f.get("left_knee_y_delta_from_baseline"); rdy = f.get("right_knee_y_delta_from_baseline")
        if ldy is not None and rdy is not None and abs(ldy-rdy) > 0.65:
            if ldy < rdy: ru = False
            else: lu = False
    return lu, ru, bool(lu and ru)

def rule_reaching_backseat(kp, f, refs):
    sw = refs["shoulder_width"]; sc = refs["shoulder_center"]; reaching = False
    if f["has_left_wrist"] and f["has_left_elbow"] and f["has_left_shoulder"]:
        lw = get_point(kp,9); le = get_point(kp,7); ls = get_point(kp,5)
        if abs(lw[0]-ls[0]) > 1.05*sw and distance(lw,le) > 0.45*sw and lw[1] > sc[1]-0.75*sw:
            reaching = True
    if f["has_right_wrist"] and f["has_right_elbow"] and f["has_right_shoulder"]:
        rw = get_point(kp,10); re = get_point(kp,8); rs = get_point(kp,6)
        if abs(rw[0]-rs[0]) > 1.05*sw and distance(rw,re) > 0.45*sw and rw[1] > sc[1]-0.75*sw:
            reaching = True
    return reaching

def rule_reaching_glove(kp, f, refs):
    if not (f["has_right_wrist"] and f["has_right_elbow"] and f["has_right_shoulder"]):
        return False
    sw = refs["shoulder_width"]; chest = refs["chest_center"]; th = refs["torso_height"]
    rw = get_point(kp,10); re = get_point(kp,8); rs = get_point(kp,6)
    dt = f.get("driver_torso_shift_delta"); da = f.get("shoulder_angle_delta")
    if (dt is not None and abs(dt) > 0.22) or (da is not None and abs(da) > 13.0):
        return False
    if GLOVE_COMPARTMENT_IS_IMAGE_RIGHT:
        toward = rw[0] > chest[0]+0.90*sw; past_e = rw[0] > re[0]+0.25*sw; past_s = rw[0] > rs[0]+0.45*sw
    else:
        toward = rw[0] < chest[0]-0.90*sw; past_e = rw[0] < re[0]-0.25*sw; past_s = rw[0] < rs[0]-0.45*sw
    extended = distance(rw, re) > 0.48*sw
    far = distance(rw, rs) > 0.95*sw
    yok = chest[1]-0.05*th < rw[1] < chest[1]+1.25*th
    return bool(toward and past_e and past_s and extended and far and yok)


def detect_posture_scenarios(kp, conf, baseline, frame_height):
    scenarios = {name: False for name in SCENARIOS}
    f, refs = extract_features(kp, conf, baseline, frame_height)
    if not f["valid"]:
        scenarios["Normal"] = True
        return scenarios, f, refs

    arms = rule_arms_crossed(kp, f, refs)
    face = rule_face_covered(f)
    hl, hr = rule_head_turn(f)
    hd = rule_head_down(f)
    sl, sr, ll, lr, rl, rr, fwd = rule_torso_and_leaning(f)
    lhu, rhu, bhu = rule_hand_up(f)
    llu, rlu, blu = rule_leg_up(f)
    rb = rule_reaching_backseat(kp, f, refs)
    rg = rule_reaching_glove(kp, f, refs)

    scenarios.update({
        "Arms Crossed": arms, "Face Covered": face,
        "Head Turn Left": hl, "Head Turn Right": hr, "Head Down": hd,
        "Leaning Forward (Pitch)": fwd, "Leaning Left": ll, "Leaning Right": lr,
        "Torso Shift Left": sl, "Torso Shift Right": sr,
        "Torso Roll Left": rl, "Torso Roll Right": rr,
        "Left Hand Up": lhu, "Right Hand Up": rhu, "Both Hands Up": bhu,
        "Left Leg Up": llu, "Right Leg Up": rlu, "Both Legs Up": blu,
        "Reaching Backseat": rb, "Reaching Glove Compartment": rg,
    })
    scenarios["Normal"] = not any(v for n, v in scenarios.items() if n != "Normal")
    return scenarios, f, refs


# ============================================================
#   POSTURE: DRAWING
# ============================================================
def draw_person_box(frame, result, idx):
    if not SHOW_PERSON_BOX or result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    if idx >= len(boxes):
        return None
    x1, y1, x2, y2 = [int(v) for v in boxes[idx]]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 80, 0), 1)
    cv2.putText(frame, f"person {confs[idx]:.2f}", (x1+4, max(y1+14, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 80, 0), 1)
    return (x1, y1, x2, y2)

def draw_pose_debug(frame, kp, conf, debug):
    for a, b in SKELETON_CONNECTIONS:
        if valid_point(kp, conf, a, KP_CONF_LOW) and valid_point(kp, conf, b, KP_CONF_LOW):
            pa = get_point(kp, a); pb = get_point(kp, b)
            cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (80, 180, 255), 2)
    for idx, name in KP_NAMES.items():
        if valid_point(kp, conf, idx, KP_CONF_LOW):
            x, y = kp[idx]
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
            if debug and SHOW_KEYPOINT_LABELS:
                cv2.putText(frame, name, (int(x)+4, int(y)-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 255, 255), 1)

def draw_anchor_debug(frame, refs):
    if not SHOW_ANCHORS or not refs["valid"]:
        return
    sc = refs["shoulder_center"]; ch = refs["chest_center"]
    cv2.circle(frame, (int(sc[0]), int(sc[1])), 4, (255, 255, 255), -1)
    cv2.circle(frame, (int(ch[0]), int(ch[1])), 4, (255, 0, 255), -1)

def draw_feature_debug(frame, f, baseline):
    y = FRAME_HEIGHT - 78; x = 18
    if baseline["ready"]:
        text = (f"dHead={f.get('driver_head_dx_delta')} dTorso={f.get('driver_torso_shift_delta')} "
                f"dAng={f.get('shoulder_angle_delta')} dLKnee={f.get('left_knee_y_delta_from_baseline')} "
                f"dRKnee={f.get('right_knee_y_delta_from_baseline')}")
    else:
        text = "Calibrating: press SPACE on a normal seated frame"
    cv2.putText(frame, text[:110], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1)

def draw_top_ui(frame, alerts, baseline_ready, frame_idx, total_frames, fps):
    x = 18; y = 28
    cv2.putText(frame, "OMS + WEIGHT", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 2)
    y += 26
    cv2.putText(frame, f"FPS {fps:4.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 220, 160), 1)
    y += 24
    if not baseline_ready:
        cv2.putText(frame, "Press SPACE on a NORMAL seated frame", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
        y += 24
    if alerts:
        for a in alerts[:MAX_ALERTS_ON_SCREEN]:
            cv2.putText(frame, f"ALERT: {a}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 2)
            y += 24
    elif baseline_ready:
        cv2.putText(frame, "Normal / no alert", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 180, 0), 1)

    prog = f"Frame {frame_idx}/{total_frames}" if total_frames > 0 else f"Frame {frame_idx}"
    cv2.putText(frame, prog, (x, FRAME_HEIGHT-14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1)
    cv2.putText(frame, "SPACE=baseline  M/F/C=profile  A=auto  D=debug  S=save  Q=quit",
                (x+150, FRAME_HEIGHT-14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1)


# ============================================================
#   LOGGING
# ============================================================
def _pt_cols(row, prefix, point, base_point=None, conf_value=None, scale=1.0):
    if point is None:
        row[f"{prefix}_x"] = None; row[f"{prefix}_y"] = None
    else:
        row[f"{prefix}_x"] = round(float(point[0]), 2); row[f"{prefix}_y"] = round(float(point[1]), 2)
    if conf_value is not None:
        row[f"{prefix}_conf"] = round(float(conf_value), 4)
    if point is not None and base_point is not None:
        dx = float(point[0]-base_point[0]); dy = float(point[1]-base_point[1])
        row[f"{prefix}_dx_base_px"] = round(dx, 2); row[f"{prefix}_dy_base_px"] = round(dy, 2)
        row[f"{prefix}_dx_base_norm"] = round(dx/max(scale, 1e-6), 4)
        row[f"{prefix}_dy_base_norm"] = round(dy/max(scale, 1e-6), 4)
    else:
        for s in ["_dx_base_px","_dy_base_px","_dx_base_norm","_dy_base_norm"]:
            row[f"{prefix}{s}"] = None

def _kp_cols(row, kp, conf, baseline):
    scale = baseline.get("shoulder_width") or 1.0
    bkp = baseline.get("baseline_kp_xy")
    for idx, name in KP_NAMES.items():
        prefix = f"kp_{idx:02d}_{name}"
        point = np.array(kp[idx], dtype=float) if (kp is not None and idx < len(kp)) else None
        cval = float(conf[idx]) if (conf is not None and idx < len(conf)) else None
        bpt = np.array(bkp[idx], dtype=float) if (bkp is not None and idx < len(bkp)) else None
        _pt_cols(row, prefix, point, bpt, conf_value=cval, scale=scale)

def build_baseline_summary(baseline):
    rows = []
    for k, v in baseline.items():
        if k in ["baseline_kp_xy", "baseline_kp_conf", "samples"]:
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append({"Field": k, "Value": v})
    return pd.DataFrame(rows)

def _scenario_col(name):
    """Turn a scenario name into a clean Excel column header, e.g.
    'Face Covered' -> 'Posture_Face_Covered'."""
    safe = name.replace(" ", "_").replace("(", "").replace(")", "")
    return f"Posture_{safe}"


def build_log_row(video_name, frame_idx, time_sec, active_alerts, refs, baseline,
                  kp, conf, weight_res: Optional[EstResult], weight_profile,
                  scenarios=None):
    # ── Shoulder & torso distances (pixels), straight from the body anchors ──
    # shoulder_width  = distance between the two shoulder keypoints (px)
    # torso_height    = distance from shoulder-centre to hip-centre (px)
    shoulder_dist_px = refs.get("shoulder_width") if refs.get("valid") else None
    torso_dist_px    = refs.get("torso_height") if refs.get("valid") else None
    hip_dist_px      = refs.get("hip_width") if refs.get("valid") else None

    row = {
        "Video_Name": video_name,
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "Frame_Index": frame_idx,
        "Time_sec": round(time_sec, 3),
        "Frame_State": "Alert" if active_alerts else "Normal",
        "Active_Alerts": " | ".join(active_alerts) if active_alerts else "Normal",
        "Alert_Count": len(active_alerts),
        "Baseline_Ready": baseline.get("ready", False),
        "Anchor_Quality": refs.get("anchor_quality", "none"),
        # ── Distances (pixels) ──
        "Shoulder_Distance_px": round(shoulder_dist_px, 2) if shoulder_dist_px is not None else None,
        "Torso_Distance_px": round(torso_dist_px, 2) if torso_dist_px is not None else None,
        "Hip_Distance_px": round(hip_dist_px, 2) if hip_dist_px is not None else None,
        # ── Weight columns ──
        "Weight_Profile": weight_profile,
        "Weight_kg": round(weight_res.weight_kg, 2) if weight_res else None,
        "Weight_lo_kg": round(weight_res.weight_lo, 2) if weight_res else None,
        "Weight_hi_kg": round(weight_res.weight_hi, 2) if weight_res else None,
        "BMI": round(weight_res.bmi, 2) if weight_res else None,
        "BMI_Label": weight_res.bmi_label if weight_res else None,
        "Volume_L": round(weight_res.volume_L, 2) if weight_res else None,
        "Scale_cm_px": round(weight_res.scale_cm_px, 5) if weight_res else None,
        "Shoulder_W_cm": round(weight_res.meas_cm["shoulder_w"], 2) if weight_res else None,
        "Torso_H_cm": round(weight_res.meas_cm["torso_h"], 2) if weight_res else None,
        "Weight_Conf": round(weight_res.confidence, 3) if weight_res else None,
    }

    # ── One TRUE/FALSE column per posture (Face Covered, Both Legs Up, ...) ──
    # Always write every column so the sheet has a stable shape, even before
    # the baseline is set (everything is False until calibration).
    for name in SCENARIOS:
        if name == "Normal":
            continue
        val = bool(scenarios[name]) if (scenarios is not None and name in scenarios) else False
        row[_scenario_col(name)] = val

    # ── Full keypoint coordinates + deltas from baseline ──
    _kp_cols(row, kp, conf, baseline)
    return row


def build_event_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse consecutive True frames per posture column into readable
    start/end intervals, e.g. 'Head Down: 15.20s - 17.40s (2.20s, 66 frames)'.

    This is a *derived* view for readability / manual QA. The frame-level
    log (Frame_Log sheet) stays the source of truth for evaluation, since
    it's what evaluate.py needs for frame-accurate precision/recall.
    """
    posture_cols = [c for c in df.columns if c.startswith("Posture_")]
    if not posture_cols or df.empty:
        return pd.DataFrame(columns=["Event", "Start_s", "End_s", "Duration_s",
                                      "Start_Frame", "End_Frame", "Frame_Count"])

    times = df["Time_sec"].to_numpy()
    frames = df["Frame_Index"].to_numpy()
    events = []

    for col in posture_cols:
        event_name = col.replace("Posture_", "").replace("_", " ")
        vals = df[col].fillna(False).astype(bool).to_numpy()

        run_start_idx = None
        for i, v in enumerate(vals):
            if v and run_start_idx is None:
                run_start_idx = i
            elif not v and run_start_idx is not None:
                run_end_idx = i - 1
                events.append({
                    "Event": event_name,
                    "Start_s": round(float(times[run_start_idx]), 3),
                    "End_s": round(float(times[run_end_idx]), 3),
                    "Duration_s": round(float(times[run_end_idx] - times[run_start_idx]), 3),
                    "Start_Frame": int(frames[run_start_idx]),
                    "End_Frame": int(frames[run_end_idx]),
                    "Frame_Count": run_end_idx - run_start_idx + 1,
                })
                run_start_idx = None
        if run_start_idx is not None:
            run_end_idx = len(vals) - 1
            events.append({
                "Event": event_name,
                "Start_s": round(float(times[run_start_idx]), 3),
                "End_s": round(float(times[run_end_idx]), 3),
                "Duration_s": round(float(times[run_end_idx] - times[run_start_idx]), 3),
                "Start_Frame": int(frames[run_start_idx]),
                "End_Frame": int(frames[run_end_idx]),
                "Frame_Count": run_end_idx - run_start_idx + 1,
            })

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df = events_df.sort_values(["Start_s", "Event"]).reset_index(drop=True)
    return events_df


def save_outputs_now(run_dir, run_name, temp_video_path, data_logs, baseline, final_save=False):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    if final_save:
        excel_path = run_dir / f"{run_name}.xlsx"
        csv_path = run_dir / f"{run_name}_Frame_Log.csv"
        video_path = run_dir / f"{run_name}.mp4"
    else:
        excel_path = run_dir / f"{run_name}_AUTOSAVE.xlsx"
        csv_path = run_dir / f"{run_name}_AUTOSAVE_Frame_Log.csv"
        video_path = None

    if data_logs:
        try:
            df = pd.DataFrame(data_logs)
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="Frame_Log", index=False)
                build_baseline_summary(baseline).to_excel(writer, sheet_name="Baseline", index=False)
                build_event_summary(df).to_excel(writer, sheet_name="Detected_Events", index=False)
        except Exception as e:
            print(f"[WARNING] Excel save failed: {e}")
            if SAVE_CSV_FALLBACK:
                try:
                    pd.DataFrame(data_logs).to_csv(csv_path, index=False, encoding="utf-8-sig")
                    print(f"[INFO] CSV fallback saved: {csv_path}")
                except Exception as ce:
                    print(f"[ERROR] CSV fallback failed: {ce}")
    else:
        (run_dir / f"{run_name}_NO_FRAME_LOG.txt").write_text(
            "No frame logs were collected before the run stopped.\n", encoding="utf-8")

    # Drop a copy of the final Excel into EXCEL_DIR (if configured).
    if final_save and EXCEL_DIR and data_logs and excel_path.exists():
        try:
            import shutil
            ed = Path(EXCEL_DIR).expanduser()
            ed.mkdir(parents=True, exist_ok=True)
            dest = ed / excel_path.name
            shutil.copy2(excel_path, dest)
            print(f"[INFO] Excel copy saved to EXCEL_DIR: {dest}")
        except Exception as e:
            print(f"[WARNING] Could not copy Excel to EXCEL_DIR: {e}")

    if final_save:
        if temp_video_path and Path(temp_video_path).exists():
            try:
                if video_path.exists():
                    c = 1
                    while (run_dir / f"{run_name}_{c}.mp4").exists():
                        c += 1
                    video_path = run_dir / f"{run_name}_{c}.mp4"
                Path(temp_video_path).rename(video_path)
            except Exception as e:
                print(f"[WARNING] Could not rename temp video: {e}")
                video_path = Path(temp_video_path)

        # Drop an extra copy of the final Excel in EXCEL_DIR.
        if EXCEL_DIR and data_logs and excel_path.exists():
            try:
                import shutil
                dest_dir = Path(EXCEL_DIR).expanduser()
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / excel_path.name
                shutil.copy2(excel_path, dest)
                print(f"[INFO] Excel copy saved to EXCEL_DIR: {dest}")
            except Exception as e:
                print(f"[WARNING] Could not copy Excel to EXCEL_DIR: {e}")

        return video_path, excel_path
    return None, excel_path


# ============================================================
#   MAIN PROCESSING
# ============================================================
def create_daily_output_folder(base_folder=BASE_FOLDER):
    today = datetime.now().strftime("%Y-%m-%d")
    d = (Path(base_folder).expanduser().resolve() / today)
    d.mkdir(parents=True, exist_ok=True)
    return d

def get_video_files(mode, path):
    path = Path(path)
    if mode == "file":
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        return [path]
    if mode == "folder":
        if not path.exists():
            raise FileNotFoundError(f"Folder not found: {path}")
        vids = []
        for ext in ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.m4v"]:
            vids.extend(path.glob(ext))
        vids = sorted(vids)
        if not vids:
            raise FileNotFoundError(f"No videos in folder: {path}")
        return vids
    raise ValueError("INPUT_MODE must be 'file' or 'folder'")


def process_video(video_path, pose_model, pose_engine, output_dir):
    video_path = Path(video_path)
    print(f"\n[INFO] Processing video: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, START_AT_SECONDS * 1000)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps is None or source_fps <= 1:
        source_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    base_name = safe_filename(video_path.stem)

    run_stamp = datetime.now().strftime("%H-%M-%S_%f")[:-3]
    run_name = f"{base_name}_oms_weight_{run_stamp}"
    run_dir = (Path(output_dir).expanduser().resolve() / run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    temp_video_path = run_dir / f"_temp_{run_name}.mp4"
    print(f"[INFO] Run folder: {run_dir}")
    print("[INFO] Press SPACE on a normal seated frame to set baseline. Q to save & quit.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter(str(temp_video_path), fourcc, source_fps, (FRAME_WIDTH, FRAME_HEIGHT))
    if not out_video.isOpened():
        print("[WARNING] mp4v failed, trying XVID AVI.")
        temp_video_path = run_dir / f"_temp_{run_name}.avi"
        out_video = cv2.VideoWriter(str(temp_video_path), cv2.VideoWriter_fourcc(*"XVID"),
                                    source_fps, (FRAME_WIDTH, FRAME_HEIGHT))
    if not out_video.isOpened():
        print("[ERROR] VideoWriter failed. Video will not be saved (Excel still works).")
        out_video = None

    baseline = create_empty_baseline()
    weight_tracker = WeightTracker()
    classifier = GenderClassifier()
    override_profile = FORCE_PROFILE
    debug = SHOW_DEBUG
    data_logs = []
    frame_idx = 0
    last_kp = last_conf = None
    fps = 0.0
    import time as _time
    t_last = _time.perf_counter()
    stopped_reason = "end_of_video"
    window_name = "OMS + Weight"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                stopped_reason = "end_of_video"
                break

            frame_idx += 1
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            annotated = frame.copy()

            now = _time.perf_counter()
            fps = ema(fps, 1.0/max(now-t_last, 1e-6), 0.15)
            t_last = now
            time_sec = frame_idx / source_fps

            active_alerts = []
            scenarios = {name: False for name in SCENARIOS}
            refs = {"valid": False, "anchor_quality": "none", "hips_visible": False}
            cur_kp = cur_conf = None

            # ── 1. YOLO-pose → posture keypoints + person box ──
            results = pose_model.predict(source=frame, conf=YOLO_CONF, imgsz=640, verbose=False)
            r = results[0]
            person_idx = 0
            if r.keypoints is not None and r.keypoints.xy is not None and len(r.keypoints.xy) > 0:
                kxy = r.keypoints.xy.cpu().numpy()
                kcf = r.keypoints.conf.cpu().numpy()
                person_idx = get_largest_person_index(r)
                if person_idx >= len(kxy):
                    person_idx = 0
                cur_kp = kxy[person_idx]
                cur_conf = kcf[person_idx]
                last_kp, last_conf = cur_kp, cur_conf

                if baseline["ready"]:
                    scenarios, f, refs = detect_posture_scenarios(cur_kp, cur_conf, baseline, FRAME_HEIGHT)
                    active_alerts = [n for n, v in scenarios.items() if v and n != "Normal"]
                else:
                    refs = get_body_reference(cur_kp, cur_conf, FRAME_HEIGHT)
                    f = {"valid": refs["valid"], "baseline_ready": False}

                draw_pose_debug(annotated, cur_kp, cur_conf, debug)
                draw_anchor_debug(annotated, refs)
                if debug:
                    draw_feature_debug(annotated, f, baseline)

            person_box = draw_person_box(annotated, r, person_idx)

            # ── 2. MediaPipe → weight estimation ──
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lms = pose_engine.detect(rgb)
            weight_res = None
            weight_profile = None
            if lms is not None:
                weight_profile = override_profile if override_profile else classifier.classify(lms, FRAME_HEIGHT, FRAME_WIDTH)
                weight_res = estimate_weight(lms, FRAME_HEIGHT, FRAME_WIDTH, weight_profile)
                if weight_res is not None:
                    weight_res.weight_kg = weight_tracker.update(weight_res.weight_kg)
                    weight_res.weight_lo = weight_res.weight_kg*0.90
                    weight_res.weight_hi = weight_res.weight_kg*1.10
                    weight_res.bmi = weight_res.weight_kg/(weight_res.height_cm/100.0)**2
                    weight_res.bmi_label = bmi_label(weight_res.bmi)
                    if debug:
                        draw_weight_measure_lines(annotated, lms, FRAME_HEIGHT, FRAME_WIDTH, weight_res)
                    draw_weight_panel(annotated, weight_res, person_box)
            else:
                weight_tracker.reset()

            # ── 3. UI + logging ──
            draw_top_ui(annotated, active_alerts, baseline["ready"], frame_idx, total_frames, fps)

            log_row = build_log_row(video_path.name, frame_idx, time_sec, active_alerts,
                                    refs, baseline, cur_kp, cur_conf, weight_res, weight_profile,
                                    scenarios=scenarios)
            log_row["Stopped_Reason"] = ""
            data_logs.append(log_row)

            if out_video is not None:
                out_video.write(annotated)
            cv2.imshow(window_name, annotated)

            # ── 4. Keys ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                stopped_reason = "user_pressed_q"; print("[INFO] Stopping, saving..."); break
            elif key == 32:  # SPACE
                if last_kp is not None and last_conf is not None:
                    baseline, _ = set_manual_baseline_from_frame(last_kp, last_conf, baseline, FRAME_HEIGHT, frame_idx)
                else:
                    print("[WARNING] No keypoints detected; cannot set baseline.")
            elif key == ord("s"):
                _, p = save_outputs_now(run_dir, run_name, temp_video_path, data_logs, baseline, False)
                print(f"[INFO] Manual autosave: {p}")
            elif key == ord("d"):
                debug = not debug; print(f"[DEBUG] {'ON' if debug else 'OFF'}")
            elif key == ord("m"):
                override_profile = "male"; weight_tracker.reset(); classifier.reset(); print("[PROFILE] Male")
            elif key == ord("f"):
                override_profile = "female"; weight_tracker.reset(); classifier.reset(); print("[PROFILE] Female")
            elif key == ord("c"):
                override_profile = "child"; weight_tracker.reset(); classifier.reset(); print("[PROFILE] Child")
            elif key == ord("a"):
                override_profile = None; weight_tracker.reset(); classifier.reset(); print("[PROFILE] Auto")

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    stopped_reason = "window_closed"; print("[INFO] Window closed, saving..."); break
            except Exception:
                pass

            if AUTOSAVE_EVERY_N_FRAMES and frame_idx % AUTOSAVE_EVERY_N_FRAMES == 0:
                _, p = save_outputs_now(run_dir, run_name, temp_video_path, data_logs, baseline, False)
                print(f"[INFO] Autosave at frame {frame_idx}: {p}")

    except KeyboardInterrupt:
        stopped_reason = "keyboard_interrupt"; print("[INFO] Interrupted, saving...")
    except Exception as e:
        stopped_reason = f"exception: {e}"; print(f"[ERROR] {e}")
    finally:
        try: cap.release()
        except Exception: pass
        try:
            if out_video is not None: out_video.release()
        except Exception: pass
        try: cv2.destroyWindow(window_name)
        except Exception: pass

        if data_logs:
            data_logs[-1]["Stopped_Reason"] = stopped_reason
        final_video_path, excel_path = save_outputs_now(
            run_dir, run_name, temp_video_path, data_logs, baseline, final_save=True)
        print(f"[INFO] Stop reason : {stopped_reason}")
        print(f"[INFO] Run folder  : {run_dir}")
        print(f"[INFO] Video saved : {final_video_path}")
        print(f"[INFO] Excel saved : {excel_path}")


def main():
    output_dir = create_daily_output_folder(BASE_FOLDER)
    video_files = get_video_files(INPUT_MODE, INPUT_PATH)
    print(f"[INFO] Output folder: {output_dir}")
    print(f"[INFO] Found {len(video_files)} video(s).")
    print("[INFO] Posture alerts need a baseline (press SPACE). Weight shows immediately.")

    pose_model = YOLO(YOLO_POSE_MODEL)         # YOLO11-pose for posture
    pose_engine = PoseEngine()                 # MediaPipe for weight

    try:
        for vf in video_files:
            process_video(vf, pose_model, pose_engine, output_dir)
    finally:
        pose_engine.close()
        cv2.destroyAllWindows()
    print("\n[INFO] All videos processed.")


if __name__ == "__main__":
    main()