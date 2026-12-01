# Evaluation Report — AI-Powered Intelligent Traffic Violation Detection & Evidence Capture System

**Generated:** 2026-11-28  
**Platform:** Local CPU Execution (`SQLite WAL`, Python 3.12, Ultralytics YOLO + EasyOCR + `ffmpeg`)

---

## 1. Ground-Truth Detection Benchmark (`VTPAI03/test/`)

Evaluated using `run_dataset_benchmark(BENCHMARK_TEST_DIR, conf=0.35, iou_thresh=0.45)` across **42** labeled real-world traffic images:

| Class | Precision | Recall | F1-Score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| **`helmet`** | 0.9221 | 0.9181 | 0.9201 | 213 | 18 | 19 |
| **`license_plate`** | 0.9312 | 0.9623 | 0.9465 | 230 | 17 | 9 |
| **`motorcyclist`** | 0.8380 | 0.9427 | 0.8873 | 181 | 35 | 11 |
| **Overall (All Classes)** | **0.8991** | **0.9412** | **0.9197** | **624** | **70** | **39** |

---

## 2. End-to-End Video Processing Benchmarks (`data/videos/`)

Measured via `process_video(..., target_analysis_fps=10.0)` with ByteTrack tracking, 1-to-1 exclusive rider ownership, 3-of-5 sliding-window temporal voting, Best-Frame ANPR, bystander privacy blur, and H.264 output encoding:

| Test Video | Frames Processed | Processing Speed | Duration (s) | Vehicles Detected | Motorcycles | Flagged Violations | Plates Recognized | Avg OCR Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `12303859_2160_3840_30fps.mp4` (4K 30fps urban intersection) | 331 | 12.36 FPS | 26.79 s | 39 | 29 | 3 | 0 | 163.72 ms |
| `12356837_3840_2160_60fps.mp4` (4K 60fps traffic) | 996 | 14.27 FPS | 69.82 s | 42 | 11 | 2 | 0 | 25.41 ms |
| `5211959-uhd_3840_2160_25fps.mp4` (4K 25fps non-traffic negative control) | 223 | 10.72 FPS | 20.81 s | 0 | 0 | 0 | 0 | 0.00 ms |

### Precision Upgrade Impact (Before vs. After Calibration)
- **Exclusive Rider Ownership (`app/vision/associator.py`)**: Assigns each COCO `person` to at most one best-fitting motorcycle with lower-body vertical anchoring (`py2 >= by1 + 0.10*bh`) and excludes adjacent-lane riders during gated 2-rider ROI triple-riding checks. Eliminated false `Triple Riding` detections on `12303859` (`BIKE_041`), `image_380` (`BIKE_003`), and `image_201` (`BIKE_001`, reduced from false `5` riders to `2`).
- **Conservative Helmet Verification (`app/vision/violation_engine.py`)**: Raised `verify_model` `no_helmet` gate to `conf >= 0.50`, filtered out noisy tiny head crops (`min(w, h) < 14 px`), and lowered `train2` helmet override to `0.35` (`92.21%` precision). Reduced false `No Helmet` alarms on distant overhead traffic (`12303859` reduced from `4` flagged events to `2`).
- **Single-Image Edge Cases (`app/vision/processor.py`)**: Unassociated `Riders == 0` motorcycles now run helmet/verify evaluation rather than defaulting to `Safe (Helmet)` (parked bikes report `Uncertain`), and `train2` `motorcyclist` fallback boxes are deduplicated against both COCO motorcycles and already-matched riders plus NMS (`IoU >= 0.50`).

---

## 3. Sample Photo Verification Results (`VTPAI03/test/`)

| Sample Image | Motorcycles (COCO) | Total Rows | Key Detections & Violations |
|---|---:|---:|---|
| `image_145_jpg...jpg` | 4 | 4 | `BIKE_002` (`No Helmet` on unhelmeted rider), `BIKE_004` (`Safe (Helmet)`), `BIKE_001`/`BIKE_003` (`Uncertain`, parked/no rider) |
| `image_201_jpg...jpg` | 1 | 1 | `BIKE_001` (`Riders: 2`, `Safe (Helmet)`, plate `JVKT6569` at 44% OCR) |
| `image_203_jpg...d3fe...jpg` | 2 | 2 | `BIKE_001` (`Triple Riding`, `Riders: 3`, plate `JLK76549` at 44% OCR) |
| `image_380_jpg...jpg` | 4 | 15 | `BIKE_003` (`Riders: 2`, `Safe (Helmet)`), `BIKE_005` (`No Helmet`) |
| `AdobeStock_135565686...jpg` | 0 | 2 | `BIKE_001` & `BIKE_002` via `Motorcyclist` fallback (`Triple Riding`, `Riders: 3` each) |

---

## 4. Automated Test Verification

- Command: `.venv/bin/pytest tests/ -v`
- Result: **30 passed** (`tests/test_dashboard.py`, `tests/test_db.py`, `tests/test_processor.py`, `tests/test_vision.py`)

---

## 5. Known Limitations & Responsible AI Safeguards

- **Distant / Angled Number Plates**: In overhead 4K street footage (`12303859`, `12356837`), small or motion-blurred plates below the anti-fabrication OCR gate (`conf < 0.35` or lacking both letters and digits) are recorded as `Not Recognized` rather than fabricated. Supplying `PLATE_RECOGNIZER_API_KEY` in `.env` enables hosted ANPR when higher plate recall on small crops is required.
- **Occlusion & Lighting**: Dense intersecting queues and heavy nighttime glare can reduce rider separation accuracy; **Low-Light Enhancement** (LAB CLAHE + Gamma 1.4) is built in for dim footage.
- **Human-in-the-Loop Governance**: The system flags potential incidents and captures raw/annotated evidence with bystander privacy blur; no automated fines or legal determinations are ever issued without authorized reviewer approval in the **Verification** tab.
