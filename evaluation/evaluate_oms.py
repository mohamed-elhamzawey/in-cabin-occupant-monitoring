"""
Author: Mohamed Elhamzawy (evaluation methodology & tooling)

Evaluate OMS posture detections against manually-labelled ground-truth tables,
across one or more videos, and produce a pooled system-wide score.

Two scores are computed for every event, at every level (per-video and pooled):

  MASKED  - "forgiving": a detection that doesn't belong to its own event is
            only counted as a false positive if it fires during a stretch of
            time where the ground truth says NOTHING was happening. If it
            fires while some OTHER real event was going on (e.g. the model
            throws random flags while the person is reaching to the
            backseat), it's treated as confusion during a real action, not a
            standalone false alarm, and is not counted against that event.

  RAW     - "actual performance": every false positive counts, full stop,
            with no forgiveness. This is the true, unadjusted number.

TP / FN are identical between the two - they only depend on whether the
model detected the *correct* event during its own ground-truth window, which
isn't affected by what else fired at the same time.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

# =====================================================
# VIDEOS - discovered automatically (see find_videos / CLI below).
# Ground truth:  data/ground_truth/GroundTruth_<ID>.csv  (or .xlsx)
# OMS output:    <oms-dir>/<ID>_oms_weight_*.xlsx  (Frame_Log sheet, or .csv)
# =====================================================

REPO = Path(__file__).resolve().parent.parent
GT_DIR = REPO / "data" / "ground_truth"
OMS_DIR = REPO / "data" / "oms_output"      # not included in the repo (private dataset)
OUTPUT_DIR = REPO / "results"
VIDEOS = []


def find_videos(gt_dir, oms_dir):
    """Pair every GroundTruth_<ID> file with the OMS output whose name starts with <ID>_."""
    videos = []
    for gt in sorted(Path(gt_dir).glob("GroundTruth_*")):
        if gt.suffix.lower() not in (".csv", ".xlsx"):
            continue
        vid = gt.stem.replace("GroundTruth_", "")
        matches = sorted(p for p in Path(oms_dir).glob(f"{vid}_*")
                         if p.suffix.lower() in (".csv", ".xlsx"))
        if not matches:
            print(f"[WARNING] No OMS output found for {vid} in {oms_dir} - skipped.")
            continue
        videos.append({"id": vid,
                       "gt": str(gt), "oms": str(matches[0])})
    return videos


# Events to drop entirely from scoring (both Masked and Raw), this run -
# e.g. a known model bug that makes a column meaningless.
EXCLUDE_EVENTS = ["Left Leg Up", "Right Leg Up"]

# Slack (seconds) allowed when matching a detection run to a ground-truth
# interval, to absorb manual-labelling imprecision at the boundary.
TOLERANCE_S = 0.25

# =====================================================
# MAP GROUND-TRUTH NAMES TO OMS COLUMNS
# =====================================================

POSE_MAP = {
    "Head Down": "Posture_Head_Down",
    "Head Turn Left": "Posture_Head_Turn_Left",
    "Head Turn Right": "Posture_Head_Turn_Right",
    "Leaning Forward (Pitch)": "Posture_Leaning_Forward_Pitch",
    "Torso Shift Left": "Posture_Torso_Shift_Left",
    "Torso Shift Right": "Posture_Torso_Shift_Right",
    "Leaning Left": "Posture_Leaning_Left",
    "Leaning Right": "Posture_Leaning_Right",
    "Reaching Backseat": "Posture_Reaching_Backseat",
    "Right Leg Up": "Posture_Right_Leg_Up",
    "Left Leg Up": "Posture_Left_Leg_Up",
    "Both Legs Up": "Posture_Both_Legs_Up",
}


# =====================================================
# LOADING
# =====================================================

def load_ground_truth(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"[ERROR] Ground-truth file not found:\n  {p}")
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    required = {"Event", "Start_s", "End_s"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[ERROR] Ground-truth file is missing columns: {sorted(missing)}\n"
                  f"        Found columns: {list(df.columns)}")
    return df


def load_oms_output(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"[ERROR] OMS output file not found:\n  {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if "Time_sec" not in df.columns:
            sys.exit("[ERROR] OMS output is missing a 'Time_sec' column.")
        return df
    try:
        df = pd.read_excel(p, sheet_name="Frame_Log")
    except ValueError:
        sys.exit(f"[ERROR] '{p.name}' has no 'Frame_Log' sheet. "
                  f"Available sheets: {pd.ExcelFile(p).sheet_names}")
    if "Time_sec" not in df.columns:
        sys.exit("[ERROR] OMS output is missing a 'Time_sec' column.")
    return df


# =====================================================
# INTERVAL HELPERS
# =====================================================

def collapse_to_runs(times, flags):
    """Collapse a boolean series (aligned with `times`) into a list of
    (start_s, end_s) runs of consecutive True values."""
    runs = []
    run_start = None
    prev_t = None
    for t, f in zip(times, flags):
        if f and run_start is None:
            run_start = t
        elif not f and run_start is not None:
            runs.append((run_start, prev_t))
            run_start = None
        prev_t = t
    if run_start is not None:
        runs.append((run_start, prev_t))
    return runs


def overlaps(a_start, a_end, b_start, b_end, tol=0.0):
    return (a_start - tol) <= b_end and (b_start - tol) <= a_end


# =====================================================
# EVALUATION (run-to-segment matching, Masked + Raw together)
# =====================================================

def evaluate_event(gt_rows_event, oms, pose_col, tol, all_gt_intervals):
    """all_gt_intervals: every (start,end) in the WHOLE ground-truth table
    for this video, across every event - used only to decide whether a
    stray detection happened during "something real" (Masked scoring)."""

    own_gt_intervals = list(zip(gt_rows_event["Start_s"], gt_rows_event["End_s"]))

    flags = oms[pose_col].fillna(False).astype(bool).to_numpy()
    times = oms["Time_sec"].to_numpy()
    detected_runs = collapse_to_runs(times, flags)

    tp, fn = 0, 0
    coverages, latencies = [], []

    for gs, ge in own_gt_intervals:
        matched = False
        best_overlap = 0.0
        earliest_detection = None

        for rs, re in detected_runs:
            if overlaps(gs, ge, rs, re, tol):
                matched = True
                overlap_duration = max(0.0, min(ge, re) - max(gs, rs))
                best_overlap = max(best_overlap, overlap_duration)
                earliest_detection = rs if earliest_detection is None else min(earliest_detection, rs)

        if matched:
            tp += 1
            gt_duration = ge - gs
            coverages.append(best_overlap / gt_duration if gt_duration > 0 else 0)
            latencies.append(max(0, earliest_detection - gs))
        else:
            fn += 1

    # ---- FP: computed once, scored two ways ----
    fp_raw = 0
    fp_masked = 0
    for rs, re in detected_runs:
        overlaps_own = any(overlaps(rs, re, gs, ge, tol) for gs, ge in own_gt_intervals)
        if overlaps_own:
            continue  # this run is contributing to a TP above, not a false alarm
        fp_raw += 1
        overlaps_anything_real = any(overlaps(rs, re, gs, ge, tol) for gs, ge in all_gt_intervals)
        if not overlaps_anything_real:
            fp_masked += 1
        # else: fired during some other genuine event -> forgiven in Masked scoring

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return round(p, 3), round(r, 3), round(f1, 3)

    p_raw, r_raw, f1_raw = prf(tp, fp_raw, fn)
    p_mask, r_mask, f1_mask = prf(tp, fp_masked, fn)

    return {
        "TP": tp, "FN": fn,
        "FP_raw": fp_raw, "FP_masked": fp_masked,
        "Precision_raw": p_raw, "Recall": r_raw, "F1_raw": f1_raw,
        "Precision_masked": p_mask, "F1_masked": f1_mask,
        "Coverage": round(np.mean(coverages), 3) if coverages else 0.0,
        "Latency_s": round(np.mean(latencies), 3) if latencies else 0.0,
        "Detected_Runs": len(detected_runs),
    }


# =====================================================
# PER-VIDEO EVALUATION
# =====================================================

def evaluate_video(video_cfg):
    gt = load_ground_truth(video_cfg["gt"])
    oms = load_oms_output(video_cfg["oms"])

    all_gt_intervals = list(zip(gt["Start_s"], gt["End_s"]))
    rows = []

    for event_name in sorted(gt["Event"].unique()):
        if event_name in EXCLUDE_EVENTS:
            continue
        if event_name not in POSE_MAP:
            print(f"[WARNING] ({video_cfg['id']}) No column mapping for '{event_name}' - skipped.")
            continue
        pose_col = POSE_MAP[event_name]
        if pose_col not in oms.columns:
            print(f"[WARNING] ({video_cfg['id']}) Column '{pose_col}' not in OMS output - skipped.")
            continue

        gt_rows = gt[gt["Event"] == event_name]
        result = evaluate_event(gt_rows, oms, pose_col, TOLERANCE_S, all_gt_intervals)
        result["Event"] = event_name
        result["GT_Segments"] = len(gt_rows)
        rows.append(result)

    full_df = pd.DataFrame(rows)  # keeps TP/FN/FP_raw/FP_masked etc. for later pooling

    display_df = pd.DataFrame()
    if not full_df.empty:
        display_df = full_df.rename(columns={
            "GT_Segments": "Ground_Truth_Count",
            "Detected_Runs": "Detected_Count",
            "Precision_raw": "Precision",
            "F1_raw": "F1",
            "Latency_s": "Delay_s",
        })[[
            "Event", "Ground_Truth_Count", "Detected_Count",
            "Precision", "Recall", "F1", "Coverage", "Delay_s",
        ]]

    return display_df, full_df, len(oms)


def pool_metrics(full_dfs, fp_col, p_col, f1_col):
    """Sum counts per event across videos, then recompute Precision/Recall/F1
    from the pooled totals (proper micro-averaging across videos)."""
    all_rows = pd.concat(full_dfs, ignore_index=True)
    grouped = all_rows.groupby("Event").agg({
        "GT_Segments": "sum", "Detected_Runs": "sum",
        "TP": "sum", "FN": "sum", fp_col: "sum",
        "Coverage": "mean", "Latency_s": "mean",
    }).reset_index()

    precisions, recalls, f1s = [], [], []
    for _, row in grouped.iterrows():
        tp, fp, fn = row["TP"], row[fp_col], row["FN"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(round(p, 3)); recalls.append(round(r, 3)); f1s.append(round(f1, 3))

    grouped["Precision"] = precisions
    grouped["Recall"] = recalls
    grouped["F1"] = f1s
    grouped["Coverage"] = grouped["Coverage"].round(3)
    grouped["Delay_s"] = grouped["Latency_s"].round(3)

    grouped = grouped.rename(columns={
        "GT_Segments": "Ground_Truth_Count",
        "Detected_Runs": "Detected_Count",
        fp_col: "False_Positives",
    })
    return grouped[[
        "Event", "Ground_Truth_Count", "Detected_Count",
        "TP", "False_Positives", "FN",
        "Precision", "Recall", "F1", "Coverage", "Delay_s",
    ]]


def overall_line(pooled_df):
    """Grand total across ALL events pooled (micro), plus mean-of-events (macro)."""
    tp, fn, fp = pooled_df["TP"].sum(), pooled_df["FN"].sum(), pooled_df["False_Positives"].sum()
    micro_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    return {
        "TP": tp, "FN": fn, "False_Positives": fp,
        "Precision (pooled)": round(micro_p, 3),
        "Recall (pooled)": round(micro_r, 3),
        "F1 (pooled)": round(micro_f1, 3),
        "Precision (avg per event)": round(pooled_df["Precision"].mean(), 3),
        "Recall (avg per event)": round(pooled_df["Recall"].mean(), 3),
        "F1 (avg per event)": round(pooled_df["F1"].mean(), 3),
    }


def weight_analysis(oms, video_id):
    if "Weight_kg" not in oms.columns:
        return
    w = oms["Weight_kg"].dropna()
    if len(w) == 0:
        return
    print(f"\n-- Weight ({video_id}) --")
    print(f"Mean={w.mean():.2f}kg  Median={w.median():.2f}kg  Std={w.std():.2f}kg  "
          f"Min={w.min():.2f}kg  Max={w.max():.2f}kg")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Evaluate OMS posture detections against ground truth")
    ap.add_argument("--gt-dir", default=str(GT_DIR))
    ap.add_argument("--oms-dir", default=str(OMS_DIR))
    ap.add_argument("--out-dir", default=str(OUTPUT_DIR))
    args = ap.parse_args(argv)
    VIDEOS[:] = find_videos(args.gt_dir, args.oms_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE = out_dir / "OMS_Evaluation_Report.xlsx"
    if not VIDEOS:
        sys.exit("[ERROR] VIDEOS list is empty - add at least one {id, gt, oms} entry.")

    full_dfs = []          # one full_df per video (has TP/FN/FP_raw/FP_masked)
    frame_counts = []      # (video_id, frame_count)
    sheets = {}

    # =====================================================
    # PHASE 1 - each video, on its own
    # =====================================================
    print("\n#############################################")
    print("# PHASE 1 - RESULTS PER VIDEO")
    print("#############################################")

    for video_cfg in VIDEOS:
        print(f"\n--- Video: {video_cfg['id']} ---")

        display_df, full_df, frame_count = evaluate_video(video_cfg)
        frame_counts.append((video_cfg["id"], frame_count))

        if display_df.empty:
            print("[WARNING] No events could be scored for this video.")
            continue

        print(display_df.to_string(index=False))
        full_dfs.append(full_df)
        sheets[f"Video_{video_cfg['id']}"[:31]] = display_df

        oms = load_oms_output(video_cfg["oms"])
        weight_analysis(oms, video_cfg["id"])

    if not full_dfs:
        sys.exit("\n[ERROR] No video produced any scoreable events - nothing to total.")

    # =====================================================
    # PHASE 2 - totals across all videos + combined result
    #           (this is the real, strict, unforgiving score)
    # =====================================================
    print("\n#############################################")
    print("# PHASE 2 - TOTALS ACROSS ALL VIDEOS")
    print("#############################################")

    print("\n-- Total frames per video --")
    frames_df = pd.DataFrame(frame_counts, columns=["Video", "Total_Frames"])
    grand_total_frames = frames_df["Total_Frames"].sum()
    print(frames_df.to_string(index=False))
    print(f"Grand total frames (all videos): {grand_total_frames}")

    pooled = pool_metrics(full_dfs, "FP_raw", "Precision_raw", "F1_raw")
    print("\n-- Combined result per event (Ground_Truth_Count / Detected_Count are totals; "
          "Precision/Recall/F1/Coverage/Delay are combined across all videos) --")
    print(pooled.to_string(index=False))

    overall = overall_line(pooled)
    print("\n-- Combined result, all events together --")
    print(pd.DataFrame([overall]).to_string(index=False))

    # =====================================================
    # PHASE 3 - masked result (forgives extra detections that
    #           happened while some OTHER real event was going on)
    # =====================================================
    print("\n#############################################")
    print("# PHASE 3 - MASKED RESULT")
    print("#############################################")
    print("(Same as Phase 2, but a false alarm is only counted if it happened")
    print(" while NOTHING was going on per ground truth. If the model threw an")
    print(" extra flag while some other real action was happening, it's forgiven.)")

    pooled_masked = pool_metrics(full_dfs, "FP_masked", "Precision_masked", "F1_masked")
    print("\n-- Combined result per event (masked) --")
    print(pooled_masked.to_string(index=False))

    overall_masked = overall_line(pooled_masked)
    print("\n-- Combined result, all events together (masked) --")
    print(pd.DataFrame([overall_masked]).to_string(index=False))

    # =====================================================
    # SAVE
    # =====================================================
    with pd.ExcelWriter(OUTPUT_FILE) as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
        frames_df.to_excel(writer, sheet_name="Total_Frames", index=False)
        pooled.to_excel(writer, sheet_name="Phase2_Combined", index=False)
        pd.DataFrame([overall]).to_excel(writer, sheet_name="Phase2_Overall", index=False)
        pooled_masked.to_excel(writer, sheet_name="Phase3_Masked", index=False)
        pd.DataFrame([overall_masked]).to_excel(writer, sheet_name="Phase3_Overall", index=False)

    # CSV copies (readable on GitHub)
    pooled.to_csv(out_dir / "combined_raw.csv", index=False)
    pooled_masked.to_csv(out_dir / "combined_masked.csv", index=False)
    pd.DataFrame([overall, overall_masked], index=["raw", "masked"]).to_csv(out_dir / "overall.csv")
    frames_df.to_csv(out_dir / "frames_per_video.csv", index=False)
    print(f"\nSaved: {OUTPUT_FILE}")
    return overall, overall_masked


if __name__ == "__main__":
    main()