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
  │     │     ├── Batched Zoomed ROI Detection (custom 4-class YOLO26s)
  │     │     └── Fallback Motorcyclist Matching (person overlap + per-head detection)
  │     └── Video Temporal Engine: Sliding-Window Voter (>= 3 of 5) + Trajectory Analyzer + Best-Frame Selector
  ├── ANPR (custom 4-class plate box -> custom ONNX CCT Plate OCR / optional Plate Recognizer API)
  ├── Privacy Blur + Annotated Evidence Frame (+ ffmpeg H.264 Clip & Output Video)
  └── SQLite WAL (SQLAlchemy) <-> 7-Tab Streamlit Control Room (@st.fragment Live Polling)
```

## Technology Stack & Custom Models

| Component | Model / Library | License / Notes |
|---|---|---|
| Vehicle & Person Tracking | Ultralytics `yolo26s.pt` + BoT-SORT (`sparseOptFlow` GMC) | AGPL-3.0 / Ultralytics |
| Helmet, No-Helmet, Plate & Motorcyclist | Custom 4-class `custom_violation_yolo26s.pt` / `.onnx` (trained from `yolo26s.pt`) | 100% Project-Owned |
| OCR / ANPR | Custom CCT `custom_indian_plate_ocr.onnx` + `plate_config.yaml` (ONNX Runtime CPU) + optional Plate Recognizer API | 100% Project-Owned |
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

### Custom 4-Class Detector (`custom_violation_yolo26s.pt`, CPU holdout `test` split: 233 images / 862 boxes, `imgsz=960`, `conf=0.35`, `iou=0.45`)
- **Overall**: `mAP@50` `0.7764`, `mAP@50-95` `0.4218`, Precision `0.808`, Recall `0.831`
- **`helmet`**: Precision `0.8158`, Recall `0.8239`, F1 `0.8198`, `mAP@50` `0.7625`
- **`no_helmet`**: Precision `0.7266`, Recall `0.7209`, F1 `0.7237`, `mAP@50` `0.6401`
- **`license_plate`**: Precision `0.8716`, Recall `0.8899`, F1 `0.8807`, `mAP@50` `0.8550`
- **`motorcyclist`**: Precision `0.8186`, Recall `0.8878`, F1 `0.8518`, `mAP@50` `0.8480`

### Custom ONNX Indian Plate OCR (`custom_indian_plate_ocr.onnx`, CPU holdout `test` split: 1,643 samples)
- **Overall**: Exact-Match Accuracy `31.10%` (`511/1643`), CER `0.1498`, Avg Latency `4.83 ms/plate`
- **Real-Crop Subset**: Exact-Match Accuracy `42.66%` (`61/143`)

## Known Limitations & Responsible AI Safeguards

- **Unreadable Plates**: Motion-blurred, angled, or distant plates failing validation (`conf < 0.35` or non-alphanumeric noise) are stored as `"Not Recognized"` rather than invented.
- **Occlusion & Lighting**: Heavy overlapping riders or severe nighttime glare can lower recall; enabling **Low-Light Mode** helps in dim CCTV scenes.
- **Perspective Calibration**: Stop-line and wrong-side rules depend on Frame-1 calibration matching camera orientation.
- **Privacy & Human Oversight**: Bystander Privacy Blur obscures uninvolved pedestrians; evidence retention cleanup purges expired records; no automated fines or legal determinations are issued.

## Docker Quick Start

Ensure your trained weights (`yolo26s.pt`, `custom_violation_yolo26s.onnx`, `custom_indian_plate_ocr.onnx`, `plate_config.yaml`) are staged in `data/models/`, then start the Control Room:

```bash
cp -n .env.example .env
docker compose up --build -d
```

Open http://localhost:8501 in your browser. Runtime SQLite data and generated evidence persist in the `traffic_data` Docker volume, while `./data/models` is mounted read-only.
