"""
===============================================================================
 SENSOR FUSION - UNIVERSAL  (Camera + Seat Load Cell, any matched dataset)
===============================================================================
 sensor_fusion_universal.py
 --------------------------
 One script for ANY matched video + seat-data pair (S03, S08, future sets).

 USAGE:
     python sensor_fusion_universal.py                     # auto-discover pair
     python sensor_fusion_universal.py S03.mp4             # match Excel by name
     python sensor_fusion_universal.py S03.mp4 data.xlsx   # explicit pair
     ... add  --reanalyze  to force recomputation.

 AUTO-DISCOVERY: the dataset token is the leading letters+digits of the file
 name (S03.mp4 -> 'S03'); the Excel/CSV sharing that token is its partner.
 Results are written per dataset:  <TOKEN>_fusion_results.csv / .xlsx

 UNIVERSAL AUTO-CALIBRATION (no hand-tuned numbers per dataset):
   1. COLUMN DETECTION  - load column = first of mtot/load/weight/mass found.
   2. SAMPLE PERIOD     - video_duration / n_rows  (the 'trimmed' convention:
                          the video keeps exactly the logged samples, so the
                          two streams span the same time; works for 1 Hz or
                          any other logging rate).
   3. SYNC LAG SCAN     - the load-change series |d load| is slid against the
                          per-sample video motion energy over +/-LAG_MAX
                          samples; the lag that maximizes event agreement
                          (load transitions matched by a motion burst within
                          +/-1 sample) is applied. Corrects imperfect trims.
   4. SEAT THRESHOLDS   - low-side Otsu: Otsu clustering restricted to values
                          <= median separates lift-off dips from the seated
                          baseline WITHOUT being skewed by impact spikes.
                          (Reproduces the hand-calibrated S08 threshold and
                          generalizes to S03's different driver weight.)
                          Impact threshold mirrored above the baseline.
   5. MOTION THRESHOLD  - robust statistics of this video's own motion signal
                          (median + 4 * scaled MAD, clamped).
   6. VIDEO-RATE SEAT   - the load signal is linearly interpolated to every
                          video frame (sample k centered at (k+0.5)*period),
                          so fusion decisions and plots run at full frame
                          rate with sub-second transition precision.

 FUSION TRUTH TABLE:
        Camera | Seat  ->  Fused state
        -------+-------+---------------------------------------------------
        YES    | YES   ->  GREEN  : Driver is available
        YES    | NO    ->  YELLOW : Driver is available
                                    (Seat Sensor is Unable to detect Driver)
        NO     | YES   ->  YELLOW : Driver is available
                                    (Camera is Unable to detect Driver)
        NO     | NO    ->  RED    : Driver is Not available

 ACTIVITY (from both sensors): STILL / MOVING / LIFT-OFF / LANDING-IMPACT.
 EVENT MATCHING: every significant load transition is matched to the nearest
 video motion burst (quantitative sync + sensor-agreement evidence), written
 to the 'Event_Matching' Excel sheet with the calibration report.

 PLAYER CONTROLS:
   SPACE play/pause | -> / D +1 frame | <- / A -1 frame | J/L jump 1 s
   HOME/END | B toggle YOLO box | +/- speed | click bottom bar to seek | Q quit

 Requirements:  pip install opencv-python pandas numpy openpyxl ultralytics
 Author      :  Dharaneesh  |  DMS/OMS Sensor Fusion  |  THI 2026
===============================================================================
"""

import os
import re
import sys
import glob
import cv2
import numpy as np
import pandas as pd

# ============================== CONFIG =======================================
# Detection
YOLO_WEIGHTS      = "yolo11n-pose.pt"  # pose model: person + keypoints
YOLO_CONF         = 0.20               # person box confidence gate
POSE_KP_CONF      = 0.30               # keypoint confidence gate
HEAD_KP_MIN       = 2                  # min visible head keypoints
                                       # (nose/eyes/ears) to accept "driver
                                       # visible" - rejects jackets/boards
                                       # detected as person-shaped objects
CAM_HOLD_SEC      = 1.5                # visible -> not-visible only after
                                       # this much sustained absence
                                       # (bridges model flicker on hard poses)
CAM_CONFIRM_SEC   = 0.30               # (legacy, kept for reference)
CAM_VIS_ON        = 0.60               # window fraction to declare visible
CAM_VIS_OFF       = 0.35               # window fraction to declare covered
YOLO_IMGSZ        = 640
DETECT_EVERY_N    = 2        # YOLO on every Nth frame (detections are held
                             # in between; motion energy always per frame)
SMOOTH_WIN_FRAMES = 9        # camera majority-vote debounce window

# Auto-calibration bounds
LAG_MAX_SAMPLES   = 10       # sync scan range (+/- samples), diagnostic
SYNC_LAG_OVERRIDE = None     # set an integer to manually shift seat data
                             # by that many samples (+ = seat data later)
MIN_EVENT_DELTA   = 3.0      # |d load| >= this counts as a transition [kg]
MOTION_THR_MIN    = 0.8      # clamp for the auto motion threshold
MOTION_THR_MAX    = 2.0
MOTION_SMOOTH_FR  = 15       # frames (~0.5 s at 30 fps)
LOAD_RATE_MOVING  = 2.0      # |d load / dt| >= this also counts as MOVING
                             # (activity is fused from BOTH sensors)

# Load column candidates (first match wins, case-insensitive)
LOAD_COLUMNS = ["mtot", "load", "weight", "mass", "m_tot"]

# Fusion states
GREEN, YELLOW_SEAT, YELLOW_CAM, RED = 0, 1, 2, 3
STATE_TEXT = {
    GREEN:       ("Driver is available", ""),
    YELLOW_SEAT: ("Driver is available", "Seat Sensor is Unable to detect Driver."),
    YELLOW_CAM:  ("Driver is available", "Camera is Unable to detect Driver."),
    RED:         ("Driver is Not available", ""),
}
STATE_NAME = {GREEN: "GREEN", YELLOW_SEAT: "YELLOW_SEAT_FAIL",
              YELLOW_CAM: "YELLOW_CAM_FAIL", RED: "RED"}

ACT_STILL, ACT_MOVE, ACT_LIFT, ACT_IMPACT = 0, 1, 2, 3
ACT_TEXT = {ACT_STILL: "STILL", ACT_MOVE: "MOVING",
            ACT_LIFT: "LIFT-OFF / JUMP-UP", ACT_IMPACT: "LANDING / IMPACT"}

# ---- player canvas geometry -------------------------------------------------
W, H          = 1280, 720
VID_X, VID_Y  = 24, 84
VID_W, VID_H  = 640, 480
PAN_X         = VID_X + VID_W + 24
PAN_W         = W - PAN_X - 24
TL_Y, TL_H    = 620, 26
SB_Y, SB_H    = 660, 18

BG        = (32, 28, 24)
CARD_BG   = (60, 53, 48)
TXT       = (235, 232, 228)
TXT_DIM   = (150, 145, 140)
C_GREEN   = (80, 190, 70)
C_YELLOW  = (40, 200, 240)
C_RED     = (60, 60, 230)
C_ACCENT  = (200, 160, 90)
C_MOTION  = (230, 200, 140)
STATE_COLOR = {GREEN: C_GREEN, YELLOW_SEAT: C_YELLOW,
               YELLOW_CAM: C_YELLOW, RED: C_RED}
ACT_COLOR = {ACT_STILL: (170, 170, 170), ACT_MOVE: (230, 200, 140),
             ACT_LIFT: (60, 170, 255), ACT_IMPACT: (180, 105, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =============================================================================
#  FILE PAIRING
# =============================================================================
def dataset_token(path):
    """Leading letters+digits of the file name: 'S03_xy.mp4' -> 'S03'."""
    m = re.match(r"([A-Za-z]+\d+)", os.path.basename(path))
    return m.group(1).upper() if m else os.path.splitext(
        os.path.basename(path))[0].upper()


def discover_pair(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    if len(args) >= 2:
        return args[0], args[1]

    videos = sorted(glob.glob("*.mp4") + glob.glob("*.avi") + glob.glob("*.mov"))
    tables = sorted(glob.glob("*.xlsx") + glob.glob("*.xls") + glob.glob("*.csv"))
    tables = [t for t in tables if "fusion_results" not in t]

    if len(args) == 1:
        video = args[0]
    elif len(videos) == 1:
        video = videos[0]
    elif len(videos) > 1:
        print("Multiple videos found:")
        for i, v in enumerate(videos):
            print(f"  [{i}] {v}")
        video = videos[int(input("Select video number: "))]
    else:
        sys.exit("ERROR: no video file found in this folder.")

    tok = dataset_token(video)
    matches = [t for t in tables if dataset_token(t) == tok]
    if len(matches) == 1:
        return video, matches[0]
    if len(matches) > 1:
        print(f"Multiple data files match '{tok}':")
        for i, t in enumerate(matches):
            print(f"  [{i}] {t}")
        return video, matches[int(input("Select data file number: "))]
    if len(tables) == 1:
        print(f"NOTE: no data file named like '{tok}*'; "
              f"using the only table found: {tables[0]}")
        return video, tables[0]
    sys.exit(f"ERROR: no seat-data file matching dataset '{tok}' found.")


def read_table(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


# =============================================================================
#  AUTO-CALIBRATION
# =============================================================================
def find_load_column(df):
    lower = {c.lower(): c for c in df.columns}
    for cand in LOAD_COLUMNS:
        if cand in lower:
            return lower[cand]
    # fallback: last numeric column
    num = df.select_dtypes(include=[np.number]).columns
    if len(num):
        print(f"WARNING: no known load column; using '{num[-1]}'.")
        return num[-1]
    sys.exit("ERROR: no numeric load column found in the data file.")


def otsu_1d(vals):
    vals = np.asarray(vals, float)
    ts = np.unique(vals)[:-1]
    best_t, best_var = None, np.inf
    for t in ts:
        lo, hi = vals[vals <= t], vals[vals > t]
        if len(lo) < 2 or len(hi) < 2:
            continue
        w = len(lo) * lo.var() + len(hi) * hi.var()
        if w < best_var:
            best_var, best_t = w, t
    return best_t


def auto_seat_thresholds(load):
    """Low-side Otsu -> lift threshold; impact mirrored above the baseline."""
    load = np.asarray(load, float)
    med = float(np.median(load))
    low_side = load[load <= med]
    t = otsu_1d(low_side)
    valid = False
    if t is not None:
        lo, hi = low_side[low_side <= t], low_side[low_side > t]
        if len(lo) and len(hi) and (hi.mean() - lo.mean()) >= 2.0:
            valid = True
    lift_thr = float(t) if valid else med - 3.0
    impact_thr = med + max(3.0, med - lift_thr)
    return lift_thr, impact_thr, med


def auto_motion_threshold(motion_s):
    """Robust burst threshold: median + scaled MAD, clamped [0.8, 2.0].
    Validated on S08 (thr 1.18 -> 14/16 dynamic events matched) and
    S03 (thr 0.80 -> best match rate of the tested formulas)."""
    med = float(np.median(motion_s))
    mad = float(np.median(np.abs(motion_s - med))) * 1.4826
    return float(np.clip(med + 1.0 * mad, MOTION_THR_MIN, MOTION_THR_MAX))


def auto_sync_lag(load, motion_per_sample, delta_kg):
    """Sync DIAGNOSTIC (never auto-applied). Under the trimmed-dataset
    convention (continuous per-row 'Time', video keeps exactly the logged
    samples) lag = 0 is correct by construction. Automatic shifting was
    tested and rejected: with only 10-40 events at 1 Hz, both event-match
    scores and cross-correlation produced confident-looking but WRONG
    offsets on both S03 (+6) and S08 (+5). The scan therefore only REPORTS
    the best-scoring lag; if it looks meaningful, verify visually in the
    player and set SYNC_LAG_OVERRIDE in the CONFIG to apply it manually."""
    if SYNC_LAG_OVERRIDE is not None:
        lag = int(SYNC_LAG_OVERRIDE)
        print(f"      SYNC_LAG_OVERRIDE = {lag} applied (manual setting).")
        return lag, -1, -1

    dload = np.abs(np.diff(load, prepend=load[0]))
    trans = np.flatnonzero(dload >= delta_kg)
    mthr = auto_motion_threshold(motion_per_sample)
    bursts = set(np.flatnonzero(motion_per_sample > mthr))
    if len(trans) == 0 or not bursts:
        return 0, 0, len(trans)

    def score(lag):
        s = 0
        for t in trans:
            for dt in (0, -1, 1):
                if (t + lag + dt) in bursts:
                    s += 1
                    break
        return s

    scores = {lag: score(lag)
              for lag in range(-LAG_MAX_SAMPLES, LAG_MAX_SAMPLES + 1)}
    best = max(scores, key=lambda l: (scores[l], -abs(l)))
    if best != 0 and scores[best] >= scores[0] + 3:
        print(f"      SYNC DIAGNOSTIC: lag {best:+d} samples scores "
              f"{scores[best]} vs {scores[0]} at lag 0. NOT applied "
              f"automatically - verify in the player and set "
              f"SYNC_LAG_OVERRIDE = {best} if the streams look shifted.")
    return 0, scores[0], len(trans)


# =============================================================================
#  ANALYSIS PIPELINE
# =============================================================================
def run_video_pass(video_path):
    """Single pass: YOLO11-POSE person detection + head-keypoint visibility
    gate + per-frame motion energy.

    WHY POSE KEYPOINTS: a plain person detector accepts person-shaped
    objects - a jacket or board held in front of the driver scores 0.4-0.7
    as 'person' (verified on S03), producing false GREEN while the driver
    is covered. A real visible driver shows head keypoints (nose/eyes/
    ears); a covering object does not. Rule: driver visible = person box
    (conf >= YOLO_CONF) AND >= HEAD_KP_MIN head keypoints above
    POSE_KP_CONF. Validated on S03: jacket 1/5 head kps -> rejected,
    board 0/5 -> rejected, driver in normal/lift/jump poses 4-5/5 ->
    accepted, driver partly beside board 4/5 -> accepted.

    TEMPORAL HYSTERESIS (asymmetric): deep head-down poses (driver bent
    into the footwell) can drop detection for a few frames. Switching to
    NOT-visible therefore requires CAM_HOLD_SEC of sustained absence;
    switching back requires CAM_CONFIRM_SEC of sustained presence. Brief
    model dropouts on a visible driver are bridged; sustained covering
    (jacket/board/blanket held for seconds) still trips correctly."""
    from ultralytics import YOLO
    model = YOLO(YOLO_WEIGHTS)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    records = []
    last = (0.0, 0, np.nan, np.nan, np.nan, np.nan)   # conf, head_kp, box
    prev_gray = None
    fidx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                (5, 5), 0)
        motion = float(np.mean(cv2.absdiff(gray, prev_gray))) \
            if prev_gray is not None else 0.0
        prev_gray = gray

        if fidx % DETECT_EVERY_N == 0:
            res = model.predict(img, conf=YOLO_CONF, imgsz=YOLO_IMGSZ,
                                verbose=False)[0]
            if len(res.boxes):
                bi = int(np.argmax([float(b.conf) for b in res.boxes]))
                conf = float(res.boxes[bi].conf)
                x1, y1, x2, y2 = [float(v) for v in res.boxes[bi].xyxy[0]]
                kp = res.keypoints[bi]
                kc = kp.conf[0].cpu().numpy() if kp.conf is not None \
                    else np.zeros(17)
                head_kp = int((kc[:5] > POSE_KP_CONF).sum())
                last = (conf, head_kp, x1, y1, x2, y2)
            else:
                last = (0.0, 0, np.nan, np.nan, np.nan, np.nan)
        conf, head_kp, x1, y1, x2, y2 = last
        visible_raw = int(conf >= YOLO_CONF and head_kp >= HEAD_KP_MIN)
        records.append((fidx, fidx / fps, conf, head_kp, x1, y1, x2, y2,
                        visible_raw, motion))
        fidx += 1
        if fidx % 600 == 0:
            print(f"  ... {fidx} frames processed")
    cap.release()

    cam = pd.DataFrame(records, columns=["frame", "t", "person_conf",
                                         "head_kp", "x1", "y1", "x2", "y2",
                                         "cam_detected_raw", "motion"])

    # Windowed Schmitt trigger on the raw visibility stream.
    # NOTE: a consecutive-run hysteresis was tried first and FAILED at full
    # frame rate: during jacket/board covering the pose model hallucinates
    # head keypoints for isolated frames, and a single such frame reset the
    # run counter, so the state never flipped to NOT-visible. The windowed
    # fraction is immune to isolated flickers in either direction:
    #   visible   -> requires >= CAM_VIS_ON  fraction of confirmed frames
    #   invisible -> requires <= CAM_VIS_OFF fraction over the same window
    # Window length = CAM_HOLD_SEC, so reporting latency is unchanged.
    win = max(3, int(round(CAM_HOLD_SEC * fps)))
    frac = (cam["cam_detected_raw"]
            .rolling(win, center=True, min_periods=1).mean().to_numpy())
    out = np.empty(len(frac), dtype=int)
    state = int(frac[0] >= 0.5)
    for i, f in enumerate(frac):
        if f >= CAM_VIS_ON:
            state = 1
        elif f <= CAM_VIS_OFF:
            state = 0
        out[i] = state
    cam["cam_visible_frac"] = frac
    cam["cam_detected"] = out
    cam["motion_s"] = cam["motion"].rolling(MOTION_SMOOTH_FR, center=True,
                                            min_periods=1).mean()
    return cam, fps


def nominal_sample_period(seat_df, video_dur, n_rows):
    """Sample period. Preferred source: the logger's own 'Time' column
    (HH:MM:SS per row) - its constant step is the true logging rate under
    the trimmed convention. Dividing video duration by row count instead
    would stretch/compress every sample slightly and the error accumulates
    to ~1 s by the end of a 5-minute recording. Fallback: duration/rows."""
    for c in seat_df.columns:
        if c.lower() == "time":
            try:
                tt = pd.to_timedelta(seat_df[c].astype(str)).dt.total_seconds()
                steps = np.diff(tt.to_numpy())
                steps = steps[(steps > 0) & (steps < 3600)]
                if len(steps):
                    step = float(pd.Series(steps).mode().iloc[0])
                    if 0.01 <= step <= 60:
                        return step, "Time column step"
            except Exception:
                pass
    return video_dur / n_rows, "video_duration / n_rows (fallback)"


def calibrate_and_fuse(cam, seat_df, load_col, fps, video_dur):
    n_rows = len(seat_df)
    load = seat_df[load_col].to_numpy(dtype=float)
    period, period_src = nominal_sample_period(seat_df, video_dur, n_rows)

    # ---- sync lag scan ------------------------------------------------------
    sample_of_frame = np.clip((cam["t"].to_numpy() / period).astype(int),
                              0, n_rows - 1)
    motion_per_sample = np.zeros(n_rows)
    for k in range(n_rows):
        sel = cam["motion_s"].to_numpy()[sample_of_frame == k]
        motion_per_sample[k] = sel.mean() if len(sel) else 0.0
    lag, n_matched, n_trans = auto_sync_lag(load, motion_per_sample,
                                            MIN_EVENT_DELTA)

    # ---- thresholds ---------------------------------------------------------
    lift_thr, impact_thr, baseline = auto_seat_thresholds(load)
    motion_thr = auto_motion_threshold(cam["motion_s"].to_numpy())

    calib = {
        "n_rows": n_rows, "video_duration_s": round(video_dur, 2),
        "fps": fps, "sample_period_s": round(period, 4),
        "sample_period_source": period_src,
        "sync_lag_samples": lag,
        "sync_events_matched": f"{n_matched}/{n_trans}",
        "load_column": load_col, "baseline_median": baseline,
        "lift_threshold": lift_thr, "impact_threshold": impact_thr,
        "motion_threshold": round(motion_thr, 3),
    }

    # ---- video-rate seat signal ---------------------------------------------
    # Every video frame gets a seat decision (video-rate analysis). The
    # DECISION uses the held sample value: each sample IS the measurement,
    # so thresholding it is exact. The linearly interpolated curve (sample k
    # centered at (k+0.5)*period) is carried along for smooth plotting only -
    # interpolation attenuates single-sample dips and would silently drop
    # brief 1-sample lift events if used for detection (verified on S08).
    t_frames = cam["t"].to_numpy() - lag * period     # apply sync lag
    sample_centers = (np.arange(n_rows) + 0.5) * period
    load_i = np.interp(t_frames, sample_centers, load)

    out = cam.copy()
    out["seat_row"] = np.clip((t_frames / period).astype(int), 0, n_rows - 1)
    out["load_raw"] = load[out["seat_row"]]
    out["load"] = load_i                              # display curve
    if "pos" in seat_df.columns:
        out["pos"] = seat_df["pos"].to_numpy()[out["seat_row"]]
    out["seat_detected"] = (out["load_raw"].to_numpy() > lift_thr).astype(int)

    # ---- fusion truth table -------------------------------------------------
    c, s = out["cam_detected"].values, out["seat_detected"].values
    state = np.full(len(out), RED)
    state[(c == 1) & (s == 1)] = GREEN
    state[(c == 1) & (s == 0)] = YELLOW_SEAT
    state[(c == 0) & (s == 1)] = YELLOW_CAM
    out["fusion_state"] = state
    out["status"]  = [STATE_TEXT[x][0] for x in state]
    out["message"] = [STATE_TEXT[x][1] for x in state]

    # ---- activity, FUSED from BOTH sensors ----------------------------------
    # MOVING = camera sees motion OR the load is changing. A quasi-static
    # weight shift is invisible to the camera but not to the load cell,
    # and vice versa - neither sensor alone decides.
    mo = out["motion_s"].values
    lraw = out["load_raw"].to_numpy()
    load_rate = np.abs(np.gradient(load_i, t_frames, edge_order=1))
    out["load_rate"] = load_rate
    act = np.full(len(out), ACT_STILL)
    act[(mo > motion_thr) | (load_rate >= LOAD_RATE_MOVING)] = ACT_MOVE
    act[lraw >= impact_thr] = ACT_IMPACT
    act[lraw <= lift_thr] = ACT_LIFT
    out["activity"] = act
    out["activity_name"] = [ACT_TEXT[a] for a in act]
    return out, calib, motion_per_sample


def match_events(load, motion_per_sample, period, motion_thr, lag):
    dload = np.diff(load, prepend=load[0])
    trans = np.flatnonzero(np.abs(dload) >= MIN_EVENT_DELTA)
    bursts = np.flatnonzero(motion_per_sample > motion_thr)
    rows = []
    for t in trans:
        kind = "load drop (lift/jump-up)" if dload[t] < 0 \
            else "load rise (landing/sit)"
        nearest = int(bursts[np.argmin(np.abs(bursts - (t + lag)))]) \
            if len(bursts) else None
        dt = (nearest - (t + lag)) if nearest is not None else None
        rows.append({"seat_sample": int(t),
                     "seat_time_s": round(t * period, 2),
                     "delta_load": round(float(dload[t]), 1),
                     "seat_event_type": kind,
                     "video_motion_time_s":
                         round(nearest * period, 2) if nearest is not None else None,
                     "dt_samples": dt,
                     "matched_within_1": (dt is not None and abs(dt) <= 1)})
    table = pd.DataFrame(rows)
    n_ok = int(table["matched_within_1"].sum()) if len(table) else 0
    summary = (f"{n_ok}/{len(table)} load transitions matched a video motion "
               f"burst within +/-1 sample period")
    return table, summary


def write_outputs(res, seat_df, calib, events, ev_summary,
                  out_csv, out_xlsx):
    res.to_csv(out_csv, index=False)

    summary = (res.groupby("seat_row")
               .agg(t_start=("t", "min"), t_end=("t", "max"),
                    load=("load_raw", "first"),
                    seat_detected=("seat_detected",
                                   lambda x: int(x.mean() >= 0.5)),
                    cam_detected=("cam_detected",
                                  lambda x: int(x.mean() >= 0.5)),
                    person_conf=("person_conf", "mean"),
                    motion=("motion_s", "mean"),
                    fusion_state=("fusion_state",
                                  lambda x: x.value_counts().idxmax()),
                    activity=("activity",
                              lambda x: x.value_counts().idxmax()))
               .reset_index())
    summary["state_name"]    = summary["fusion_state"].map(STATE_NAME)
    summary["activity_name"] = summary["activity"].map(ACT_TEXT)

    calib_df = pd.DataFrame(list(calib.items()),
                            columns=["parameter", "value"])

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        calib_df.to_excel(xw, sheet_name="Calibration_Report", index=False)
        summary.to_excel(xw, sheet_name="Per_Sample_Summary", index=False)
        events.to_excel(xw, sheet_name="Event_Matching", index=False)
        res.to_excel(xw, sheet_name="Per_Frame_Log", index=False)
        seat_df.to_excel(xw, sheet_name="Seat_Raw", index=False)

    print("\n================ CALIBRATION ==================")
    for k, v in calib.items():
        print(f"  {k:<22} {v}")
    print("\n================ FUSION SUMMARY ================")
    total = len(res)
    for k in (GREEN, YELLOW_SEAT, YELLOW_CAM, RED):
        n = int((res["fusion_state"] == k).sum())
        print(f"  {STATE_NAME[k]:<18} {n:6d} frames  ({100*n/total:5.1f} %)")
    print("\n  Activity distribution:")
    for a in (ACT_STILL, ACT_MOVE, ACT_LIFT, ACT_IMPACT):
        n = int((res["activity"] == a).sum())
        print(f"  {ACT_TEXT[a]:<18} {n:6d} frames  ({100*n/total:5.1f} %)")
    print("\n  State segments (video time):")
    st = res["fusion_state"].values
    chg = np.flatnonzero(np.diff(st)) + 1
    bounds = np.concatenate(([0], chg, [len(st)]))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 5:            # suppress <5-frame flickers in the report
            continue
        print(f"   {res['t'].iloc[a]:7.2f}s - {res['t'].iloc[b-1]:7.2f}s : "
              f"{STATE_NAME[st[a]]}")
    print(f"\n  EVENT MATCHING: {ev_summary}")
    print("===============================================")


def run_analysis(video_path, excel_path, out_csv, out_xlsx):
    print(f"[1/4] Seat data: {excel_path}")
    seat_df = read_table(excel_path)
    load_col = find_load_column(seat_df)
    print(f"      {len(seat_df)} rows | load column '{load_col}' "
          f"range {seat_df[load_col].min()}-{seat_df[load_col].max()}")

    print(f"[2/4] Video pass (YOLO11 + motion energy): {video_path}")
    cam, fps = run_video_pass(video_path)
    video_dur = len(cam) / fps
    print(f"      {len(cam)} frames @ {fps:.2f} fps = {video_dur:.1f}s")

    print("[3/4] Auto-calibration + video-rate fusion ...")
    res, calib, motion_per_sample = calibrate_and_fuse(
        cam, seat_df, load_col, fps, video_dur)

    print("[4/4] Event matching + writing results ...")
    events, ev_summary = match_events(
        seat_df[load_col].to_numpy(dtype=float), motion_per_sample,
        calib["sample_period_s"], calib["motion_threshold"],
        calib["sync_lag_samples"])
    write_outputs(res, seat_df, calib, events, ev_summary, out_csv, out_xlsx)
    print(f"\nAnalysis done  ->  {out_csv}   {out_xlsx}")


# =============================================================================
#  PRESENTATION PLAYER
# =============================================================================
def put(img, text, org, scale=0.55, color=TXT, thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def rounded_rect(img, p1, p2, color, r=10):
    x1, y1 = p1; x2, y2 = p2
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


class Player:
    def __init__(self, video_path, results_csv, dataset, lift_thr):
        self.dataset = dataset
        self.lift_thr = lift_thr
        self.res = pd.read_csv(results_csv)
        self.n = len(self.res)
        self.state   = self.res["fusion_state"].to_numpy()
        self.load    = self.res["load"].to_numpy(dtype=float)
        self.motion  = self.res["motion_s"].to_numpy(dtype=float)
        self.conf    = self.res["person_conf"].to_numpy(dtype=float)
        self.camdet  = self.res["cam_detected"].to_numpy()
        self.seatdet = self.res["seat_detected"].to_numpy()
        self.act     = self.res["activity"].to_numpy()
        self.headkp  = self.res["head_kp"].to_numpy() \
            if "head_kp" in self.res.columns else np.full(self.n, -1)
        self.lrate   = self.res["load_rate"].to_numpy(dtype=float) \
            if "load_rate" in self.res.columns else np.zeros(self.n)
        self.boxes   = self.res[["x1", "y1", "x2", "y2"]].to_numpy()
        self.status  = self.res["status"].tolist()
        self.msg     = self.res["message"].tolist()

        # auto plot range from this dataset's data
        lo = np.nanmin(self.load); hi = np.nanmax(self.load)
        pad = max(2.0, (hi - lo) * 0.15)
        self.plot_lo, self.plot_hi = lo - pad, hi + pad

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = min(self.n, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        self.idx = 0
        self.playing = False
        self.speed = 1.0
        self.show_box = True
        self.frame = None
        self._read_frame(0)

        self.tl_x1, self.tl_x2 = VID_X, W - 24
        strip_w = self.tl_x2 - self.tl_x1
        self.strip = np.zeros((TL_H, strip_w, 3), np.uint8)
        for x in range(strip_w):
            k = self.state[min(int(x / strip_w * self.n), self.n - 1)]
            self.strip[:, x] = STATE_COLOR[k]

    def _read_frame(self, idx):
        idx = int(np.clip(idx, 0, self.n - 1))
        if idx != self.idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = self.cap.read()
        if ok:
            if img.shape[1] != VID_W or img.shape[0] != VID_H:
                img = cv2.resize(img, (VID_W, VID_H))
            self.frame = img
            self.idx = idx

    def seek(self, idx):
        self._read_frame(idx)

    def step(self, d):
        self.playing = False
        self._read_frame(self.idx + d)

    def draw(self):
        i = self.idx
        cv = np.full((H, W, 3), BG, np.uint8)
        k = int(self.state[i])
        col = STATE_COLOR[k]

        put(cv, f"DRIVER PRESENCE  -  SENSOR FUSION   [{self.dataset}]",
            (VID_X, 40), 0.9, TXT, 2)
        put(cv, "Camera (NIR + YOLO11)  x  Seat Load Cell", (VID_X, 66),
            0.5, TXT_DIM)

        vid = self.frame.copy()
        if self.show_box and not np.isnan(self.boxes[i][0]) \
                and self.conf[i] >= 0.20:
            x1, y1, x2, y2 = self.boxes[i].astype(int)
            bc = (90, 220, 90) if self.camdet[i] else (70, 70, 220)
            lbl = f"driver {self.conf[i]:.2f}" if self.camdet[i] \
                else "object (no head kps)"
            cv2.rectangle(vid, (x1, y1), (x2, y2), bc, 2)
            put(vid, lbl, (x1 + 4, max(18, y1 - 8)), 0.5, bc, 1)
        cv[VID_Y:VID_Y+VID_H, VID_X:VID_X+VID_W] = vid
        cv2.rectangle(cv, (VID_X-2, VID_Y-2), (VID_X+VID_W+2, VID_Y+VID_H+2),
                      col, 2)

        bx1, by1, bx2, by2 = PAN_X, VID_Y, PAN_X + PAN_W, VID_Y + 88
        rounded_rect(cv, (bx1, by1), (bx2, by2), col)
        dark = (30, 30, 30)
        put(cv, self.status[i], (bx1 + 18, by1 + 38), 0.8, dark, 2)
        sub = self.msg[i] if isinstance(self.msg[i], str) and self.msg[i] \
            else "Both sensors confirm the driver."
        put(cv, sub, (bx1 + 18, by1 + 68), 0.5, dark, 1)

        cy = by2 + 12
        cards = [
            ("CAMERA",
             "DETECTED" if self.camdet[i] else "NOT DETECTED",
             C_GREEN if self.camdet[i] else C_RED,
             (f"conf {self.conf[i]:.2f}  head kps {int(self.headkp[i])}/5"
              if self.headkp[i] >= 0 else f"conf {self.conf[i]:.2f}")
             if self.camdet[i] else
             ("object blocks driver" if self.conf[i] >= 0.20
              else "no driver in view")),
            ("SEAT SENSOR",
             "DETECTED" if self.seatdet[i] else "NOT DETECTED",
             C_GREEN if self.seatdet[i] else C_RED,
             f"load: {self.load[i]:.0f}  (thr {self.lift_thr:.0f})"),
            ("DRIVER ACTIVITY",
             ACT_TEXT[int(self.act[i])],
             ACT_COLOR[int(self.act[i])],
             f"cam {self.motion[i]:.2f} | load {self.lrate[i]:.1f}/s"),
        ]
        for name, val, vcol, extra in cards:
            rounded_rect(cv, (PAN_X, cy), (PAN_X + PAN_W, cy + 64), CARD_BG)
            put(cv, name, (PAN_X + 18, cy + 24), 0.5, TXT_DIM, 1)
            put(cv, val, (PAN_X + 18, cy + 52), 0.62, vcol, 2)
            put(cv, extra, (PAN_X + PAN_W - 240, cy + 52), 0.48, TXT, 1)
            cv2.circle(cv, (PAN_X + PAN_W - 28, cy + 22), 8, vcol, -1,
                       cv2.LINE_AA)
            cy += 76

        # dual-signal plot (auto-scaled)
        px1, py1 = PAN_X, cy
        px2, py2 = PAN_X + PAN_W, VID_Y + VID_H
        rounded_rect(cv, (px1, py1), (px2, py2), CARD_BG)
        put(cv, "SEAT LOAD", (px1 + 18, py1 + 22), 0.46, C_ACCENT)
        put(cv, "+  VIDEO MOTION", (px1 + 130, py1 + 22), 0.46, C_MOTION)
        gx1, gy1, gx2, gy2 = px1 + 46, py1 + 32, px2 - 16, py2 - 24
        lo, hi = self.plot_lo, self.plot_hi
        def Y(v): return int(gy2 - (v - lo) / (hi - lo) * (gy2 - gy1))
        def X(j): return int(gx1 + j / max(1, self.n - 1) * (gx2 - gx1))
        yt = Y(self.lift_thr)
        cv2.line(cv, (gx1, yt), (gx2, yt), (110, 110, 190), 1, cv2.LINE_AA)
        for v in np.linspace(lo, hi, 4)[1:3]:
            put(cv, f"{v:.0f}", (px1 + 10, Y(v) + 4), 0.4, TXT_DIM)
        mmax = max(1e-6, float(np.nanmax(self.motion)))
        def Ym(v):
            return int(gy2 - min(v / mmax, 1.0) * (gy2 - gy1) * 0.6)
        stepj = max(1, self.n // 600)
        mpts = np.array([[X(j), Ym(self.motion[j])]
                         for j in range(0, self.n, stepj)], np.int32)
        cv2.polylines(cv, [mpts], False, C_MOTION, 1, cv2.LINE_AA)
        pts = np.array([[X(j), Y(self.load[j])]
                        for j in range(0, self.n, stepj)], np.int32)
        cv2.polylines(cv, [pts], False, C_ACCENT, 2, cv2.LINE_AA)
        cx = X(i)
        cv2.line(cv, (cx, gy1), (cx, gy2), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(cv, (cx, Y(self.load[i])), 5, (255, 255, 255), -1,
                   cv2.LINE_AA)
        put(cv, f"{self.load[i]:.0f}", (min(cx + 8, gx2 - 40), gy1 + 14),
            0.5, (255, 255, 255), 1)

        ly = TL_Y - 22
        for cst, lbl, dx in ((C_GREEN, "Both sensors OK", 0),
                             (C_YELLOW, "One sensor failed", 210),
                             (C_RED, "Driver not available", 430)):
            cv2.rectangle(cv, (VID_X + dx, ly - 11), (VID_X + dx + 14, ly + 3),
                          cst, -1)
            put(cv, lbl, (VID_X + dx + 22, ly + 2), 0.48, TXT_DIM)
        t = i / self.fps
        put(cv, f"t = {t:7.2f} s   frame {i}/{self.n-1}   "
                f"speed {self.speed:.2f}x   "
                f"{'PLAYING' if self.playing else 'PAUSED'}",
            (W - 500, ly + 2), 0.5, TXT)

        cv[TL_Y:TL_Y+TL_H, self.tl_x1:self.tl_x2] = self.strip
        cv2.rectangle(cv, (self.tl_x1, TL_Y), (self.tl_x2, TL_Y+TL_H),
                      (90, 84, 78), 1)
        cv2.rectangle(cv, (self.tl_x1, SB_Y), (self.tl_x2, SB_Y + SB_H),
                      CARD_BG, -1)
        fx = int(self.tl_x1 + i / (self.n - 1) * (self.tl_x2 - self.tl_x1))
        cv2.rectangle(cv, (self.tl_x1, SB_Y), (fx, SB_Y + SB_H),
                      (120, 110, 100), -1)
        for yy in (TL_Y - 2, SB_Y - 2):
            cv2.line(cv, (fx, yy), (fx, yy + (TL_H if yy < SB_Y else SB_H) + 4),
                     (255, 255, 255), 2)
        put(cv, "SPACE play/pause   </> or A/D step 1 frame   J/L jump 1 s   "
                "B toggle box   +/- speed   click bar to seek   Q quit",
            (VID_X, H - 16), 0.45, TXT_DIM)
        return cv

    def on_mouse(self, event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            drag = (event == cv2.EVENT_LBUTTONDOWN or
                    (flags & cv2.EVENT_FLAG_LBUTTON))
            if drag and TL_Y - 6 <= y <= SB_Y + SB_H + 6 \
                    and self.tl_x1 <= x <= self.tl_x2:
                frac = (x - self.tl_x1) / (self.tl_x2 - self.tl_x1)
                self.seek(int(frac * (self.n - 1)))

    def run(self):
        wname = f"{WINDOW_TITLE_BASE} [{self.dataset}]"
        cv2.namedWindow(wname, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(wname, self.on_mouse)
        while True:
            cv2.imshow(wname, self.draw())
            delay = max(1, int(1000 / (self.fps * self.speed))) \
                if self.playing else 30
            key = cv2.waitKeyEx(delay)

            if self.playing and self.idx < self.n - 1:
                self._read_frame(self.idx + 1)
            elif self.playing:
                self.playing = False

            if key == -1:
                continue
            k = key & 0xFFFFFF
            if k in (27, ord('q'), ord('Q')):
                break
            elif k == 32:
                self.playing = not self.playing
            elif k in (ord('d'), ord('D'), 0x270000, 65363):
                self.step(+1)
            elif k in (ord('a'), ord('A'), 0x250000, 65361):
                self.step(-1)
            elif k in (ord('l'), ord('L')):
                self.seek(self.idx + int(self.fps))
            elif k in (ord('j'), ord('J')):
                self.seek(self.idx - int(self.fps))
            elif k in (0x240000, 65360):
                self.seek(0)
            elif k in (0x230000, 65367):
                self.seek(self.n - 1)
            elif k in (ord('b'), ord('B')):
                self.show_box = not self.show_box
            elif k in (ord('+'), ord('=')):
                self.speed = min(4.0, self.speed * 2)
            elif k in (ord('-'), ord('_')):
                self.speed = max(0.25, self.speed / 2)
        self.cap.release()
        cv2.destroyAllWindows()


WINDOW_TITLE_BASE = "Driver Presence - Sensor Fusion"


# =============================================================================
#  MAIN
# =============================================================================
def main():
    force = "--reanalyze" in sys.argv
    video, table = discover_pair(sys.argv)
    tok = dataset_token(video)
    out_csv  = f"{tok}_fusion_results.csv"
    out_xlsx = f"{tok}_fusion_results.xlsx"

    print(f"Dataset [{tok}]   video: {video}   data: {table}")
    for p in (video, table):
        if not os.path.exists(p):
            sys.exit(f"ERROR: '{p}' not found.")

    needs = force or not os.path.exists(out_csv)
    if not needs:
        cols = pd.read_csv(out_csv, nrows=1).columns
        if "head_kp" not in cols or "load_rate" not in cols \
                or "cam_visible_frac" not in cols:
            print("Existing results are from an older version -> "
                  "re-running with the pose-keypoint pipeline.")
            needs = True
    if needs:
        print("=== ANALYSIS PASS ===")
        run_analysis(video, table, out_csv, out_xlsx)
        print("\n=== STARTING PLAYER ===")
    else:
        print(f"Found existing {out_csv} -> starting player directly.")
        print("(Add --reanalyze to recompute.)")

    # lift threshold for the player display, from the calibration sheet
    try:
        calib = pd.read_excel(out_xlsx, sheet_name="Calibration_Report")
        lift_thr = float(calib.loc[calib.parameter == "lift_threshold",
                                   "value"].iloc[0])
    except Exception:
        lift_thr = float(np.nanmedian(
            pd.read_csv(out_csv)["load"])) - 3.0

    Player(video, out_csv, tok, lift_thr).run()


if __name__ == "__main__":
    main()
