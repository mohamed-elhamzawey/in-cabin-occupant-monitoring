# In-Cabin Occupant Monitoring – Posture Detection, Weight Estimation & Sensor Fusion

![tests](../../actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

M.Sc. Automotive Engineering team project at **Technische Hochschule Ingolstadt** (2026):
*"Anthropometric AI Systems for Occlusion Avoidance Inside the Vehicle"*,
supervised by Prof. Dr. Alessandro Zimmer and Dipl.-Ing. Joed Lopes da Silva.

The system watches the driver with a camera and a seat with four load cells. It detects
**posture events** (head turns, leaning, torso shifts, reaching to the back seat, legs up …),
estimates **body weight from the camera image**, and **fuses camera and seat data** to decide
whether the driver is present and what they are doing.

> **My role (Mohamed Elhamzawy):** I designed and built the **evaluation methodology and
> tooling** – ground-truth annotation tool, multi-video evaluation script, raw vs. masked
> scoring, pooled vs. per-event metrics and the weight-stability analysis – and contributed
> to the **sensor fusion** work. The detection and fusion algorithms were developed by the
> team (see [Credits](#credits)).

---

## Key results (10 videos, 20 386 frames, 236 labelled events)

| Metric | Raw (every false alarm counts) | Masked (motion-induced confusion forgiven) |
|---|---|---|
| **Precision** | 0.147 | **0.594** |
| **Recall** | 0.873 | 0.873 |
| **F1** | 0.251 | **0.707** |
| Coverage of event duration | 0.449 | 0.449 |
| Mean detection delay | 0.25 s | 0.25 s |

- **88 % of all false alarms** (1 058 of 1 199) happened *while another real, labelled movement
  was going on*: the rule-based detector fires several posture flags at once when the person moves.
  Masked scoring separates this from true "out of nowhere" false alarms.
- **Recall is high (0.87)** – real events are rarely missed; the weakness is extra flags.
- **Camera weight estimate:** standard deviation 26.3 kg over all frames, **8.5 kg** when only
  calm, neutral-posture frames are used → weight is only reliable while the occupant sits still.
- **Single leg vs. both legs** cannot be separated → *Left/Right Leg Up* excluded from scoring.

Full tables: [`results/`](results/) – per event, per video, raw vs. masked, weight statistics.

## How the evaluation works

```mermaid
flowchart LR
    V["Recorded cabin video"] --> A["Ground-truth annotator<br/>(tools/ground_truth_annotator.html)"]
    A --> GT["Ground-truth table<br/>Event, Start_s, End_s"]
    V --> OMS["OMS detector<br/>(oms/oms_detector.py)"]
    OMS --> LOG["Per-frame log<br/>posture flags + weight"]
    GT --> E["evaluate_oms.py"]
    LOG --> E
    E --> R["Precision / Recall / F1<br/>Coverage / Delay<br/>raw + masked, pooled + per event"]
```

1. **Annotate** – open `tools/ground_truth_annotator.html` in a browser, load a video, step
   through it frame by frame and click an event button at its start and end. Export as
   `GroundTruth.xlsx` (frame-accurate start/end times).
2. **Detect** – the OMS script runs over the same video and logs every frame
   (posture flags and weight estimate).
3. **Match** – consecutive detected frames become *runs*. A run that overlaps a ground-truth
   interval of the same event (± 0.25 s tolerance for labelling imprecision) is a **true positive**;
   a missed interval is a **false negative**; any other run is a **false positive**.
4. **Score two ways**
   - **Raw:** every false positive counts – the strict, worst-case number.
   - **Masked:** a false positive is forgiven if it happened while *another* real event was
     underway (motion-induced confusion). Recall, coverage and delay are identical in both.
5. **Aggregate two ways**
   - **Pooled:** add TP/FP/FN of all events, then compute one score – frequent events dominate.
   - **Average per event:** score each event, then average – a rare, badly detected event
     is not hidden behind common ones.

## Repository structure

```
evaluation/
├── evaluate_oms.py        # multi-video evaluation (raw/masked, pooled/per event)   – my work
└── weight_analysis.py     # weight statistics, all frames vs. calm frames            – my work
tools/
└── ground_truth_annotator.html   # browser tool for labelling event start/end      – my work
data/ground_truth/         # 10 ground-truth tables (CSV)                              – my work
results/                   # evaluation results (CSV)                                 – my work
oms/
├── oms_detector.py        # posture (YOLO11-pose) + weight (MediaPipe) detector      – team
└── testing/               # dataset and live-camera test scripts                      – team
sensor_fusion/
└── sensor_fusion.py       # camera + seat load-cell fusion                            – team, I contributed
tests/                     # unit tests for the evaluation logic (run in CI)
```

The recorded videos, images and the raw per-frame detector logs are **not included**:
they show real test persons and are part of a private dataset.

## Run it

```bash
pip install -r requirements.txt
pytest -v                               # unit tests, no private data needed

# Re-run the evaluation (needs the private per-frame detector logs):
#   put <ID>_oms_weight_*.xlsx files into data/oms_output/, then
python evaluation/evaluate_oms.py       # writes results/OMS_Evaluation_Report.xlsx + CSVs
```

The script reproduces the precision, recall and F1 values above exactly from the original logs.

## Sensor fusion (summary)

Decision-level fusion of a YOLO11-pose camera channel and a 4-load-cell seat channel:

| Camera | Seat | Fused state |
|---|---|---|
| person | occupied | 🟢 driver available |
| person | empty | 🟡 driver available (seat sensor cannot detect driver) |
| none | occupied | 🟡 driver available (camera cannot detect driver) |
| none | empty | 🔴 driver not available |

Seat thresholds (Otsu), motion threshold and the time lag between video and seat data are
calibrated automatically per recording, and every load-cell event is matched to a camera motion
burst to check that both sensors agree.

## Limitations

- Posture detection depends on a **baseline neutral posture** set per occupant.
- Ground truth was **labelled manually** by one annotator → small timing uncertainty.
- Recordings were made **in the dark** → face-based drowsiness/attention could not be evaluated;
  a smaller test in bright light showed lower delay and working face features.
- Limited number of recordings and test persons.

## Credits

Team: Amirhosein Alikhani, Ashrith, Ashwini Krishna, Chitiki Reddy Dharneesh, Md Owaise,
Mohamed Esha M, Mohamed Elhamzawy, Mohit Chaudhari, Shriram Kumar, Tharun.
Sensor fusion script: Dharaneesh (with team contributions).
Supervision: Prof. Dr. Alessandro Zimmer, Dipl.-Ing. Joed Lopes da Silva – THI, Faculty of
Electrical Engineering and Information Technology.
