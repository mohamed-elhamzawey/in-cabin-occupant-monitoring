"""Tests for the evaluation logic, using small synthetic data (no private data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
from evaluate_oms import collapse_to_runs, evaluate_event, overlaps  # noqa: E402


def _oms(flags, fps=10.0):
    t = np.arange(len(flags)) / fps
    return pd.DataFrame({"Time_sec": t, "Posture_X": flags})


def test_collapse_to_runs():
    times = [0, 1, 2, 3, 4, 5]
    flags = [0, 1, 1, 0, 1, 1]
    assert collapse_to_runs(times, flags) == [(1, 2), (4, 5)]


def test_overlaps_with_tolerance():
    assert not overlaps(0, 1, 1.2, 2)
    assert overlaps(0, 1, 1.2, 2, tol=0.25)


def test_perfect_detection():
    # GT event 1.0-2.0 s, detection exactly there
    flags = [0] * 10 + [1] * 11 + [0] * 10
    gt = pd.DataFrame({"Event": ["X"], "Start_s": [1.0], "End_s": [2.0]})
    r = evaluate_event(gt, _oms(flags), "Posture_X", 0.0, [(1.0, 2.0)])
    assert (r["TP"], r["FN"], r["FP_raw"], r["FP_masked"]) == (1, 0, 0, 0)
    assert r["Precision_raw"] == 1.0 and r["Recall"] == 1.0


def test_missed_event_counts_as_false_negative():
    flags = [0] * 40
    gt = pd.DataFrame({"Event": ["X"], "Start_s": [1.0], "End_s": [2.0]})
    r = evaluate_event(gt, _oms(flags), "Posture_X", 0.0, [(1.0, 2.0)])
    assert (r["TP"], r["FN"]) == (0, 1)
    assert r["Recall"] == 0.0


def test_masked_forgives_false_alarm_during_other_real_event():
    # Own event X at 0.5-1.0 s (detected). Stray X detection at 2.0-2.5 s,
    # while a DIFFERENT real event happens at 1.8-2.8 s -> raw FP, masked forgiven.
    flags = [0] * 5 + [1] * 6 + [0] * 9 + [1] * 6 + [0] * 14
    gt_own = pd.DataFrame({"Event": ["X"], "Start_s": [0.5], "End_s": [1.0]})
    all_gt = [(0.5, 1.0), (1.8, 2.8)]
    r = evaluate_event(gt_own, _oms(flags), "Posture_X", 0.0, all_gt)
    assert r["TP"] == 1
    assert r["FP_raw"] == 1
    assert r["FP_masked"] == 0
    assert r["Precision_raw"] == 0.5 and r["Precision_masked"] == 1.0


def test_masked_keeps_false_alarm_when_nothing_happens():
    # Stray detection at 3.0-3.5 s while ground truth says nothing happens.
    flags = [0] * 5 + [1] * 6 + [0] * 19 + [1] * 6 + [0] * 4
    gt_own = pd.DataFrame({"Event": ["X"], "Start_s": [0.5], "End_s": [1.0]})
    r = evaluate_event(gt_own, _oms(flags), "Posture_X", 0.0, [(0.5, 1.0)])
    assert r["FP_raw"] == 1 and r["FP_masked"] == 1


def test_detection_delay():
    # Event starts at 1.0 s, detector fires at 1.3 s -> 0.3 s delay
    flags = [0] * 13 + [1] * 8 + [0] * 10
    gt = pd.DataFrame({"Event": ["X"], "Start_s": [1.0], "End_s": [2.0]})
    r = evaluate_event(gt, _oms(flags), "Posture_X", 0.0, [(1.0, 2.0)])
    assert abs(r["Latency_s"] - 0.3) < 1e-6


def test_ground_truth_tables_are_well_formed():
    gt_dir = Path(__file__).resolve().parent.parent / "data" / "ground_truth"
    files = sorted(gt_dir.glob("GroundTruth_*.csv"))
    assert len(files) == 10
    total = 0
    for f in files:
        df = pd.read_csv(f)
        assert {"Event", "Start_s", "End_s"} <= set(df.columns)
        assert (df["End_s"] >= df["Start_s"]).all()
        total += len(df)
    assert total > 0
