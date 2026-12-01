# AI-Powered Intelligent Traffic Violation Detection & Evidence Capture System

End-to-end local AI traffic surveillance platform for vehicle and motorcycle detection, ByteTrack multi-frame tracking, helmet and triple-riding violation detection, stop-line & wrong-side trajectory analysis, number plate recognition (ANPR), forensic evidence capture, SQLite WAL persistence, and human-in-the-loop verification.

## Problem Statement

Manual review of urban traffic CCTV footage is slow, error-prone, and unscalable. This prototype automates violation screening across uploaded/sample traffic videos and CCTV snapshots while keeping every flagged incident subject to authorized human verification (no automated fines or legal decisions).

## System Architecture

```text
Traffic Photo (Photo Detection) / Uploaded Traffic Video (Live Video Monitoring)
  ├── Optional Low-Light Enhancement (LAB CLAHE + Gamma 1.4)
  ├── 4K-Safe Resizer (<= 1280px) + Frame-1 Trajectory Calibration (Stop-Line & Flow Direction)
  ├── Photo Pipeline (process_single_image) & Video Pipeline (process_video / JobManager)
  │     ├── COCO YOLO26s (+ BoT-SORT GMC + High-Precision Every-Frame / Adaptive FPS Stride for video)
  │     ├── Geometry (+ Velocity-Coherence for video) Rider Associator
  │     │     ├── Smart Gating (rider_count == 2 -> low-conf triple-riding ROI pass)
  │     │     ├── Batched Zoomed ROI Fusion (train2 + HF helmet verifier)
  │     │     └── Fallback Motorcyclist Matching (person overlap + per-head verification)
  │     └── Video Temporal Engine: Sliding-Window Voter (>= 3 of 5) + Trajectory Analyzer + Best-Frame Selector
  ├── ANPR (train2 -> Koushim fallback -> EasyOCR / optional Plate Recognizer API)
  ├── Privacy Blur + Annotated Evidence Frame (+ ffmpeg H.264 Clip & Output Video)
  └── SQLite WAL (SQLAlchemy) <-> 7-Tab Streamlit Control Room (@st.fragment Live Polling)
```

## Technology Stack & Pre-Trained Models

| Component | Model / Library | License / Notes |
|---|---|---|
| Vehicle & Person Tracking | Ultralytics `yolo26s.pt` + BoT-SORT (`sparseOptFlow` GMC) | AGPL-3.0 / Ultralytics |
| Helmet, Plate & Motorcyclist | `traffic_helmet_plate.pt` (YOLOv8, Roboflow dataset) | CC BY 4.0 |
| Helmet Verification | `sharathhhhh/safetyHelmet-detection-yolov8` (`helmet_verify.pt`) | Public HuggingFace weights |
| Plate Localization Fallback | `Koushim/yolov8-license-plate-detection` (`plate_fallback.pt`) | Public HuggingFace weights |
| OCR / ANPR | EasyOCR (`en`, CPU) + optional Plate Recognizer API | Apache-2.0 / API |
| Backend & Persistence | Python 3.12, OpenCV, SQLAlchemy 2.x (SQLite WAL), `ffmpeg` | Local |
| Dashboard & Charts | Streamlit + Plotly + Pandas | 7-Tab Interactive Control Room (`Overview`, `Photo Detection`, `Live Video Monitoring`, `Violation Records`, `Evidence Gallery`, `Verification`, `Evaluation & Settings`) |

## Project Structure

```text
├── app/
│   ├── config.py          # Environment variables, model paths, thresholds
│   ├── db/
│   │   ├── models.py      # Camera, Vehicle, Violation, Evidence, Verification, ProcessingRun
│   │   └── database.py    # SQLite WAL engine, CRUD, audit trail, retention purge, ZIP export
│   ├── vision/
│   │   ├── models_loader.py     # Thread-safe model cache, tracker reset, label normalization
│   │   ├── associator.py        # Geometric + velocity-coherence rider matching & triple gating
│   │   ├── anpr.py              # Plate localization, CLAHE+upscale, anti-fabrication OCR gate
│   │   ├── violation_engine.py  # Conservative fusion, sliding-window voter, trajectory & best-frame
│   │   ├── evidence.py          # Low-light mode, privacy blur, JPG + H.264 clip writer
│   │   └── processor.py         # Photo detection, Live Video JobManager (every-frame/adaptive FPS), calibration & benchmark
│   └── dashboard/
│       ├── main.py            # 7-tab Streamlit Control Room entrypoint, header & router
│       ├── theme.py           # Civic Forensic Dispatch CSS tokens, badges, plate chips & Plotly styling
│       ├── views_monitor.py   # Overview, Photo Scan & Live Video Monitoring (@st.fragment)
│       └── views_forensics.py # Records, Evidence Gallery, Verification Triage & Eval/Ops
├── data/
│   ├── models/            # Staged YOLO weights + train2 training metrics/curves
│   ├── videos/            # Staged photo uploads, snapshot outputs & backend video engine outputs
│   ├── dataset/           # VTPAI03 real labeled splits: train (681), valid (64), test (42)
│   ├── benchmark_test/    # 42 labeled test images (VTPAI03/test/)
│   ├── evidence/          # Annotated & raw violation evidence images
│   ├── clips/             # Short H.264 violation video clips
│   └── plates/            # Cropped number plate images
└── tests/                 # Unit & integration tests (pytest)
```

## Setup & Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Optional `.env` keys (the system runs 100% locally without external API keys):
- `PLATE_RECOGNIZER_API_KEY`: optional hosted ANPR fallback/primary API.
- `TARGET_ANALYSIS_FPS`: default `10` (controls CPU analysis stride on 30/60fps footage).
- `RETENTION_DAYS`: default `30` (used by Evidence Retention Cleanup).

## Running the Application & Tests

```bash
# Run automated test suite
.venv/bin/pytest tests/ -v

# Launch the Streamlit Control Room
.venv/bin/streamlit run app/dashboard/main.py
```

## Database Schema

- **`cameras`**: `camera_id`, `camera_name`, `location`, `video_source`, `created_at`
- **`vehicles`**: `id`, `vehicle_id`, `vehicle_type`, `registration_number`, `first_detected_at`, `last_detected_at`, `source_video_id`
- **`violations`**: `event_id`, `vehicle_id`, `vehicle_type`, `violation_type`, `registration_number`, `ocr_confidence`, `rider_count`, `timestamp`, `confidence_score`, `camera_id`, `run_id`, `verification_status`
- **`evidence`**: `evidence_id`, `event_id`, `image_path`, `raw_image_path`, `video_path`, `number_plate_crop`, `created_at`
- **`verifications`**: `verification_id`, `event_id`, `reviewer_status`, `corrected_plate`, `reviewer_notes`, `reviewed_at` (append-only audit log)
- **`processing_runs`**: execution telemetry (`processing_fps`, frame progress, counts, OCR latency, output video path)

## Benchmark & Evaluation Summary

Evaluated locally on the 42-image labeled benchmark (`data/benchmark_test/`, `conf=0.35`, `iou=0.45`):
- **Overall**: Precision `0.8991`, Recall `0.9412`, F1 `0.9197`
- **`helmet`**: Precision `0.9221`, Recall `0.9181`, F1 `0.9201`
- **`license_plate`**: Precision `0.9312`, Recall `0.9623`, F1 `0.9465`
- **`motorcyclist`**: Precision `0.8380`, Recall `0.9427`, F1 `0.8873`

## Known Limitations & Responsible AI Safeguards

- **Unreadable Plates**: Motion-blurred, angled, or distant plates failing validation (`conf < 0.35` or non-alphanumeric noise) are stored as `"Not Recognized"` rather than invented.
- **Occlusion & Lighting**: Heavy overlapping riders or severe nighttime glare can lower recall; enabling **Low-Light Mode** helps in dim CCTV scenes.
- **Perspective Calibration**: Stop-line and wrong-side rules depend on Frame-1 calibration matching camera orientation.
- **Privacy & Human Oversight**: Bystander Privacy Blur obscures uninvolved pedestrians; evidence retention cleanup purges expired records; no automated fines or legal determinations are issued.
