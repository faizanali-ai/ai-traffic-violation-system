# Implementation Plan: AI Traffic Violation Detection & Evidence Capture System

## Goal Description
Build an end-to-end, competition-grade **AI-Powered Intelligent Traffic Violation Detection & Evidence Capture System** running locally on CPU (`i9-13900H`) with a **Unified Streamlit Control Room + Modular Python Engine** and **SQLite WAL (SQLAlchemy)** persistence.

Reuses verified high-value assets from `/home/mohdfaizanali/Desktop/my projects/VTPAI03`:
1. **`VTPAI03/runs/detect/train2/weights/best.pt`**: User-trained 30-epoch YOLOv8 model (**mAP@50 = 0.930**, Precision `0.867`, Recall `0.875`) detecting `{helmet, license_plate, motorcyclist}` (`CC BY 4.0` Roboflow dataset).
2. **Real 4K Traffic Videos & 42 Labeled Test Images**: `12303859_2160_3840_30fps.mp4`, `12356837_3840_2160_60fps.mp4`, and `VTPAI03/test/` (`42` annotated images for real Precision/Recall/F1 evaluation).

---

## Finalized System Architecture

```mermaid
flowchart TD
    IN["Video Upload (MP4/AVI) / VTPAI03 Samples / CCTV Images"] --> PRE["Optional Low-Light Mode (Adaptive CLAHE + Gamma)"]
    PRE --> CAL["Frame-1 Visual Calibration (Stop-Line + Direction + Privacy Blur)"]
    CAL --> JOB["Background Worker Thread (JobManager + Cancel Flag + Tracker Reset)"]
    JOB --> DOWN["4K-Safe Resizer (Max 1280px Buffer) + Rolling 3s Deque"]
    DOWN -->|Adaptive Stride: Target Analysis FPS| COCO["COCO YOLO + ByteTrack (Vehicles & Persons)"]
    DOWN -->|Skipped frames| CARRY["Overlay Carry-Forward (Smooth Output Video)"]
    COCO --> ASSOC["Geometry + Velocity-Coherence Rider Associator"]
    ASSOC -->|Smart Gating: if riders==2| TRIPLE["Batched Low-Conf Triple-Riding ROI Pass (>=3 Riders)"]
    ASSOC -->|Zoomed Motorcycle+Rider Crops| BATCH["Batched train2 (helmet, plate, motorcyclist) + HF sharathhhhh Helmet Verifier"]
    BATCH --> VOTE["Conservative Fusion + Sliding-Window Voting (>=3 of 5) + Deduplication"]
    TRIPLE --> VOTE
    COCO -->|All Vehicles| TRAJ["Centroid Trajectory Analyzer (Stop-Line / Wrong-Side)"]
    TRAJ --> VOTE
    VOTE --> BEST["Best-Frame Selector (Max Sharpness x Area per Track)"]
    BEST -->|On Peak / Track Exit| ANPR["train2 Plate Box + Koushim Fallback + EasyOCR (Anti-Fabrication Gate)"]
    BEST --> EV["Evidence Writer (Privacy Blur + Annotated Image + ffmpeg H.264 Clip)"]
    ANPR --> DB[("SQLite WAL via SQLAlchemy + Repeat-Offender Lookup")]
    EV --> DB
    CARRY --> VID["Annotated Output Video (ffmpeg H.264)"]
    DB --> UI["Streamlit Control Room (st.fragment Live Polling + 6 Tabs + ZIP/MD Exports)"]
    VID --> UI
```

---

## Deep Engineering Safeguards

1. **Zoomed ROI Crop Fusion (Fixes Distant-Bike Blindness):** Diagnostic runs proved full-frame `train2` misses small bikes in 4K street footage (`{}` at 10–50% of `12303859`). We locate motorcycles via COCO+ByteTrack first, crop each Motorcycle+Rider union ROI, and run batched `train2` + `sharathhhhh/safetyHelmet-detection-yolov8` on those zoomed crops.
2. **Conservative Conflict Resolution (No False "Absence = Violation"):**
   - **Safe (`Helmet`):** `train2` detects `helmet` overlapping the head (`>= 0.40`) OR `sharathhhhh` predicts `With Helmet` (`>= 0.50`).
   - **No Helmet Vote:** `sharathhhhh` explicitly predicts `Without Helmet` (`>= 0.45`) AND `train2` finds no overlapping `helmet` (`>= 0.40`).
   - **Uncertain:** Blurry/tiny ambiguous heads are skipped instead of generating false violations.
3. **CPU Optimization (Target Analysis FPS + Batching + Smart Gating):**
   - `stride = max(1, round(video_fps / target_analysis_fps))` (default `10` checks/sec → stride 3 on 30fps, stride 6 on 60fps).
   - Batched crop inference (`model(crops_list)`) in one forward pass.
   - Smart gating: low-conf triple-riding ROI check runs **only** when initial `rider_count == 2`; helmet inference skips locked/confirmed tracks except every ~10th check (still updating sharpness for Best-Frame ANPR).
4. **Ultralytics Tracker Isolation:** Explicitly resets `coco_model.predictor = None` under a job lock at the start of every run so ByteTrack IDs never bleed between consecutive videos.
5. **4K RAM Guard & H.264 Browser Playback:** Rolling 3s raw buffers are stored at max `1280px` edge; evidence clips and full annotated videos are transcoded via `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`.
6. **Best-Frame ANPR + Anti-Fabrication Gate:** Buffers sharpest/largest crop (`laplacian_var * sqrt(area)`), runs `train2` plate localization (fallback `Koushim/yolov8-license-plate-detection` + lower-ROI), CLAHE + 2.5x upscale + `EasyOCR` (optional `PLATE_RECOGNIZER_API_KEY`), and rejects low-conf (`< 0.35`) or non-alphanumeric noise as `"Not Recognized"`.
7. **Low-Light Enhancement Toggle:** Optional adaptive CLAHE on L-channel (LAB) + gamma correction (`gamma=1.4`) before detection & OCR for nighttime/dim CCTV scenarios.

---

## Proposed Changes

### 1. Asset Staging
- Copy `VTPAI03/runs/detect/train2/weights/best.pt` → `data/models/traffic_helmet_plate.pt`
- Copy `VTPAI03/yolov10n.pt` → `data/models/yolov10n.pt` (alongside `yolo11n.pt`)
- Copy `VTPAI03/static/12303859_2160_3840_30fps.mp4` and `VTPAI03/static/12356837_3840_2160_60fps.mp4` → `data/videos/`
- Download/cache `sharathhhhh/safetyHelmet-detection-yolov8` (`best.pt`) and `Koushim/yolov8-license-plate-detection` (`best.pt`) into `data/models/`

---

### 2. Database & Persistence Layer (`app/db/`)

#### [NEW] `app/db/models.py`
- `Camera`, `Vehicle`, `Violation`, `Evidence`, `Verification` (append-only audit trail), and `ProcessingRun` (FPS, duration, counts, plate recognition rate, avg OCR latency).

#### [NEW] `app/db/database.py`
- SQLAlchemy 2.x with `PRAGMA journal_mode=WAL` for concurrent background writes + UI reads.
- CRUD, filtering, `submit_verification(...)`, `get_repeat_offender_counts()` (flags plates seen across `>= 2` incidents), `purge_old_evidence(retention_days)`, `get_dashboard_stats()`, `get_evaluation_metrics()`, `export_violations_df()`, and `create_evidence_zip(event_id)`.

---

### 3. Vision, Benchmark & Violation Engine (`app/vision/`)

#### [NEW] `app/vision/models_loader.py`
- Thread-safe singleton cache for `coco_model`, `traffic_custom_model` (`train2`), `helmet_verify_model` (`sharathhhhh`), `plate_fallback_model` (`Koushim`), and `ocr_reader` (`EasyOCR`).
- Normalized helmet label classifier checking negative terms (`without`, `no_helmet`, `no-helmet`, `head`) before positive (`helmet`).

#### [NEW] `app/vision/associator.py`
- Geometric + velocity-coherence rider-to-motorcycle matching + gated low-conf ROI pass when `rider_count == 2`.

#### [NEW] `app/vision/anpr.py`
- Plate localization (`train2` → `Koushim` → lower-ROI), CLAHE + 2.5x upscale, `EasyOCR` + optional Plate Recognizer API, strict anti-fabrication validation (`"Not Recognized"` fallback).

#### [NEW] `app/vision/violation_engine.py`
- Sliding-window temporal voting (`>= 3` of last `5` sampled frames) per `(track_id, violation_type)` + deduplication + Best-Frame selector + Stop-Line / Wrong-Side centroid geometry checks across all vehicle classes.

#### [NEW] `app/vision/evidence.py`
- Low-light preprocessor (LAB CLAHE + gamma), bystander Privacy Blur (Gaussian blur on non-violating person heads/plates), raw/annotated evidence image writer, plate crop saver, and `ffmpeg` H.264 3–5s rolling-buffer clip writer.

#### [NEW] `app/vision/processor.py`
- `JobManager` running background `threading.Thread` execution with `cancel_event`, tracker reset, adaptive analysis FPS stride, batched ROI fusion, smart gating, overlay carry-forward, incremental DB commits, and H.264 output encoding.
- Plus `process_single_image()` (for CCTV photo uploads) and `run_dataset_benchmark()` (evaluates Precision, Recall, F1-score directly against `VTPAI03/test/` ground-truth labels!).

---

### 4. Streamlit Control Room (`app/dashboard/`)

#### [NEW] `app/dashboard/main.py`
6-tab Streamlit Control Room with `@st.fragment(run_every=1.0)` live polling and custom control-room status badges:
1. **Overview Dashboard:** KPI cards + Plotly charts (Violations by Type, Verification Status, Timeline).
2. **Live Video & Image Analysis:** Video Upload / `VTPAI03` Sample Videos / Single CCTV Snapshot + 1-click Synthetic Test Clip generator; Frame-1 Stop-Line & Direction calibration; Low-Light Enhancement & Privacy Blur toggles; Target Analysis FPS slider; live preview, progress bar, Cancel button, live violation feed, and H.264 playback.
3. **Violation Records:** Filter by Violation Type, Verification Status, Camera ID, Registration Number, Date; Repeat-Offender plate badges; CSV / JSON export.
4. **Evidence Gallery:** Annotated Image, Raw Image, Number Plate Crop, OCR confidence, playable H.264 evidence clip, and **1-click Download Evidence Bundle (.zip)**.
5. **Verification Module:** Approve / Reject / Mark Unreadable / Manual Plate Correction + Reviewer Notes + full `Verification` audit history (no automated fines).
6. **Evaluation & Settings:** Verified precision, Plate Recognition %, Unreadable %, Processing FPS, **Run Benchmark on `VTPAI03/test/` (42 labeled images → Precision / Recall / F1)**, **1-click Markdown Evaluation Report Export**, and **Evidence Retention Cleanup**.

---

### 5. Documentation & Tests

#### [MODIFY] `README.md`
- Full Section 18 & 20 documentation (architecture, models & licenses, setup, DB schema, known limitations).

#### [NEW] `tests/test_pipeline.py`
- Unit & integration tests covering association, helmet label normalization, conservative fusion, temporal voting, ANPR gate, stop-line/wrong-side geometry, SQLite CRUD + audit + retention + ZIP bundle, and synthetic video pipeline smoke test.

---

## Verification Plan

### Automated Tests
```bash
.venv/bin/pytest tests/ -v
```

### Real-World & UI Verification
1. Run `run_dataset_benchmark()` on `VTPAI03/test/` (`42` images) and verify Precision, Recall, and F1-score output.
2. Process `12303859_2160_3840_30fps.mp4` and `12356837_3840_2160_60fps.mp4` end-to-end and verify tracking, detections, evidence images, plate crops, and H.264 clips.
3. Launch `.venv/bin/streamlit run app/dashboard/main.py` and verify all 6 tabs, live polling, filters, exports, verification persistence, and video playback.

---

## Execution Workflow (Antigravity Setup)

Follow this 5-phase workflow when implementing in a fresh conversation:

1. **Phase 1 — Asset Staging & Config (`ponytail` discipline):**
   - Create `data/models/`, stage `VTPAI03` weights (`train2/weights/best.pt` → `data/models/traffic_helmet_plate.pt`, `yolov10n.pt` → `data/models/yolov10n.pt`), copy `VTPAI03` sample videos into `data/videos/`, and download HuggingFace `.pt` weights (`sharathhhhh`, `Koushim`).
   - Update `app/config.py` with `MODELS_DIR`, `TARGET_ANALYSIS_FPS`, and benchmark paths.
2. **Phase 2 — TDD Core Engine (`test-driven-development` + `sharp-edges`):**
   - Write failing tests first in `tests/test_pipeline.py`, then implement leanly:
     - `app/db/{models.py, database.py}` (SQLite WAL, 5 challenge tables + `ProcessingRun`, repeat-offender lookup, retention purge, ZIP export).
     - `app/vision/{models_loader.py, associator.py, anpr.py, violation_engine.py, evidence.py, processor.py}`.
   - Run `.venv/bin/pytest tests/ -v` until green; index with `codebase-memory-mcp` / `graphify extract . --code-only`.
3. **Phase 3 — Control-Room UI (`frontend-craft` / `impeccable`):**
   - Build `app/dashboard/main.py` with `@st.fragment` live polling and clean control-room hierarchy across all 6 tabs.
4. **Phase 4 — End-to-End Real Data + Browser Verification (`verification-before-completion`):**
   - Run real pipeline checks on `12303859_2160_3840_30fps.mp4`, `12356837_3840_2160_60fps.mp4`, and the 42-image `VTPAI03/test/` F1 benchmark.
   - Start Streamlit and inspect live rendered tabs, video playback, and filtering via the `browser` subagent.
5. **Phase 5 — Final Security & Quality Gate (`gatekeeper` + `ponytail-sec`):**
   - Run `gatekeeper` subagent + `ponytail-sec` checks across the diff (upload filename/path safety, thread locks, zero hardcoded secrets, zero dead code), finalize `README.md`, and create the Walkthrough.
