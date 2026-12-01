# Hackathon Presentation Deck & Demo Script

## Slide Deck Outline (Section 18.5)

### Slide 1: Title & Problem Statement
- **Title:** AI-Powered Intelligent Traffic Violation Detection & Evidence Capture System
- **Problem:** Urban traffic police monitor thousands of hours of CCTV footage manually—slow, error-prone, and unscalable for detecting unhelmeted riders, triple riding, stop-line jumping, and wrong-side driving while organizing court-ready evidence.
- **Goal:** Turn raw traffic photos and videos into structured, searchable, privacy-preserving violation intelligence with mandatory human-in-the-loop review.

### Slide 2: Proposed Solution
- **7-Tab Streamlit Control Room** powered by a modular local Python vision engine and **SQLite WAL** persistence:
  1. **Overview** — Real-time KPIs & Plotly analytics
  2. **Photo Detection** — Instant multi-photo inference, vehicle/rider breakdown & plate crops
  3. **Live Video Monitoring** — MP4/AVI upload, Frame-1 visual calibration, live `@st.fragment` tracking feed & H.264 playback
  4. **Violation Records** — Multi-filter search (`Type`, `Status`, `Camera`, `Plate`, `Date`), repeat-offender flagging, CSV/JSON export
  5. **Evidence Gallery** — Annotated + raw frames, plate crops, H.264 clips, 1-click `.zip` evidence bundle
  6. **Verification** — Approve / Reject / Mark Unreadable + manual plate correction + append-only audit trail
  7. **Evaluation & Settings** — Ground-truth F1 benchmark runner, video run history, Markdown report export, retention purge & reset

### Slide 3: System Architecture
- **Preprocessing:** 4K-safe resizer (`<= 1280px`), optional LAB CLAHE + Gamma 1.4 Low-Light Enhancement, Frame-1 Stop-Line & Flow Direction calibration.
- **Detection & Tracking:** `yolo26n.pt` + ByteTrack for multi-frame vehicle/person IDs (`BIKE_001`) + `High-Precision Every-Frame` (`stride=1`) or adaptive CPU FPS stride.
- **Rider Association & Violation Engine:** Exclusive 1-to-1 rider-to-motorcycle matching + gated 2-rider low-conf ROI triple-riding check + batched zoomed ROI fusion (`traffic_helmet_plate.pt` + `helmet_verify.pt`) + 3-of-5 sliding-window temporal voting + centroid trajectory analyzer.
- **Evidence & Persistence:** Best-Frame Selector (`Laplacian sharpness × sqrt(area)`), ANPR (`train2` → `plate_fallback.pt` → EasyOCR / optional Plate Recognizer API with anti-fabrication gate), bystander privacy blur, `ffmpeg` H.264 clips, SQLite WAL.

### Slide 4: Pre-Trained Models & Tech Stack
- **Vehicle & Person Tracking:** Ultralytics `yolo26n.pt` + ByteTrack
- **Helmet, Plate & Motorcyclist:** `traffic_helmet_plate.pt` (YOLOv8, CC BY 4.0)
- **Helmet Verification:** `sharathhhhh/safetyHelmet-detection-yolov8` (`helmet_verify.pt`)
- **Plate Fallback & OCR:** `Koushim/yolov8-license-plate-detection` (`plate_fallback.pt`) + EasyOCR (`en`) + optional Plate Recognizer API
- **Stack:** Python 3.12, OpenCV, SQLAlchemy 2.x (SQLite WAL), Streamlit, Plotly, `ffmpeg`, `pytest`

### Slide 5: Key Engineering Innovations
- **Zoomed ROI Crop Fusion:** Fixes small-bike blindness in 4K footage by cropping each Motorcycle+Rider union ROI for batched helmet/plate inference.
- **Exclusive Rider Ownership + Conservative Voting:** Prevents side-by-side lane bleed (`Triple Riding` false positives) and requires explicit `no_helmet` evidence (`>= 0.50`, `>= 14px`) across 3 of 5 sampled frames.
- **Anti-Fabrication ANPR & Privacy-by-Design:** Rejects weak/noisy OCR strings as `Not Recognized`, blurs uninvolved bystanders (`apply_privacy_blur`), enforces path-containment on uploads/deletes/ZIPs, and mandates human verification before any action.

### Slide 6: Benchmark & Evaluation Results
- **42-Image Ground-Truth Benchmark (`VTPAI03/test/`):**
  - **Overall:** Precision `0.8991` · Recall `0.9412` · **F1 `0.9197`**
  - **`helmet`:** F1 `0.9201` (Precision `0.9221`)
  - **`license_plate`:** F1 `0.9465` (Precision `0.9312`)
  - **`motorcyclist`:** F1 `0.8873` (Recall `0.9427`)
- **4K Video CPU Performance:** `12.4–14.3 FPS` processing throughput (`12303859`, `12356837`) and `0` false positives on non-traffic negative control (`5211959`).
- **Automated Test Suite:** `29/29` unit & integration tests passing (`pytest`).

### Slide 7: Challenges & Limitations
- **Small/Blurred Overhead Plates:** Distant 4K plates `< 15px` tall can fall below OCR threshold (`Not Recognized` instead of guessing; optional Plate Recognizer API mitigates this).
- **Dense Intersecting Queues:** Heavy occlusion between scooters requires tight vertical/1-to-1 rider ownership and temporal smoothing.
- **Perspective Sensitivity:** Stop-line and wrong-side checks depend on Frame-1 calibration matching the camera view.

### Slide 8: Future Improvements
- Multi-camera RTSP stream ingestion with async worker pool
- GPU TensorRT / ONNX Runtime export for 60+ FPS multi-stream inference
- Dedicated multi-line/perspective-rectified ANPR super-resolution model
- Role-based access control (RBAC) & PostgreSQL/S3 production deployment

---

## Demonstration Video Script (~3 Minutes, Section 18.4)

1. **[0:00–0:25] Intro & Overview Tab:** Launch `.venv/bin/streamlit run app/dashboard/main.py`, show clean **Overview** Control Room.
2. **[0:25–1:15] Live Video Monitoring:** Open **Live Video Monitoring**, upload a traffic `.mp4`, demonstrate **Frame-1 Trajectory Calibration** (toggle Stop-Line Y & Permitted Direction so the orange line and flow arrow render live on Frame 1), toggle **High-Precision Every-Frame** or FPS slider, click **Start Video Analysis**, show real-time progress bar, live preview, and **Annotated Output Video (H.264)** playback.
3. **[1:15–1:45] Photo Detection:** Switch to **Photo Detection**, analyze sample/uploaded photos (`image_145`, `image_203`, `AdobeStock`), show side-by-side annotated photo, vehicle/rider breakdown table, and cropped number plates.
4. **[1:45–2:25] Records, Evidence Gallery & Verification:** Filter **Violation Records**, open **Evidence Gallery** to inspect bystander privacy blur, H.264 violation clip, plate crop, and download the `.zip` evidence bundle. Open **Verification** to approve/correct a plate and show the append-only audit log.
5. **[2:25–3:00] Evaluation & Responsible AI:** Open **Evaluation & Settings**, show **Video Processing Run History**, run the 42-image **Ground-Truth F1 Benchmark**, export `evaluation_report.md`, and highlight privacy blur + retention cleanup + human-review safeguard.
