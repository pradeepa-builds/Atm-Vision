# ATM VISION – AI-Assisted ATM CCTV Evidence Analysis System

ATM Vision is a Python/Flask web application that assists fraud investigators in reviewing long ATM CCTV recordings. It automatically samples video frames, detects human presence using **YOLOv8 Nano**, locates possible face-like regions using **OpenCV Haar Cascades**, evaluates frame sharpness and brightness, ranks the clearest candidate frames (0–100), and generates downloadable CSV and JSON investigation reports.

> **Ethical & Legal Disclaimer**
>
> ATM Vision provides AI-assisted visual analysis to help investigators review CCTV footage. AI-generated detections and ranking scores are not proof of identity, wrongdoing, or criminal activity. All findings must be verified by authorised human investigators.

---

## 1. Project Overview & Problem Statement

### Problem Statement
Investigating ATM fraud using CCTV footage is time-consuming because investigators must manually scrub through long surveillance recordings to find usable frames. Dim lighting, motion blur, overhead camera angles, and partially covered faces make manual inspection slow and error-prone.

### Proposed Solution
ATM Vision automates the initial triage of ATM surveillance clips:
- Accepts authorised CCTV video uploads (`MP4`, `AVI`, `MOV`, `MKV`, `M4V`) with transaction metadata.
- Streams videos frame-by-frame without loading entire recordings into memory.
- Samples frames at configurable intervals (`1`, `2`, `5`, or `10` seconds).
- Detects people (COCO class `0`) using **YOLOv8 Nano**.
- Detects non-identifying face-like regions using **OpenCV Haar Cascades**.
- Measures image sharpness (Variance of Laplacian) and brightness (grayscale mean).
- Computes a transparent **Candidate-Frame Relevance / Quality Score (0–100)** and retains up to 30 top frames.
- Preserves untouched original frames separately from annotated preview frames.
- Persists every job in **SQLite** and generates downloadable **CSV** and **JSON** reports.

### Objectives
- Reduce manual CCTV review time for investigators.
- Keep all detection and ranking math transparent and configurable.
- Enforce strict non-identification boundaries (no facial recognition or guilt scoring).
- Run reliably on standard Windows laptops using CPU by default.

---

## 2. Main Features

- **Modern Fintech Investigation UI**: Dark-navy & blue dashboard with clean light-grey content cards, responsive gallery, lightbox viewer, and original vs. annotated frame toggle.
- **Drag-and-Drop Upload & Validation**: Validates file extensions, 0-byte files, upload limits (250 MB default), and corrupted/unreadable video streams.
- **Streaming Video Processing**: Uses OpenCV `VideoCapture.grab()` and `read()` to skip non-sampled frames with bounded memory.
- **Dual Visual Outputs**: Untouched original candidate frames and separate AI-annotated previews.
- **SQLite Persistence**: Automatic schema creation for `analyses` and `candidate_frames` tables.
- **Audit-Ready Exports**: Downloadable CSV and JSON reports containing timestamps, quality metrics, and candidate paths.

---

## 3. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Backend | Python 3, Flask, Werkzeug |
| AI Person Detection | Ultralytics YOLOv8 Nano (`yolov8n.pt`, CPU default, optional GPU) |
| Face-Like Region Detection | OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) |
| Image Quality & Math | OpenCV, NumPy |
| Database | SQLite (`instance/atm_vision.db`) |
| Reports | Python `csv` and `json` modules |

---

## 4. Architecture & Workflow

```
User Browser (HTML/CSS/JS)
   │
   ▼
Flask Web Application (app.py)
   ├── Security & Validation (extensions, size, secure_filename, job_id regex)
   ├── Video Processor (video_processor/processor.py)
   │      ├── OpenCV VideoCapture streaming extraction
   │      ├── PersonDetector (video_processor/detector.py -> YOLOv8 Nano)
   │      ├── FaceRegionDetector (video_processor/detector.py -> Haar Cascade)
   │      └── Quality & Scoring (video_processor/quality_analyzer.py)
   ├── SQLite Database (database.py -> instance/atm_vision.db)
   └── Evidence Storage & Reports (results/<job_id>/original & annotated, CSV/JSON)
```

---

## 5. Folder Structure

```
ATM-Vision/
├── app.py                     # Flask application, routes, report downloads, error handlers
├── config.py                  # Paths, validation limits, model config, scoring weights
├── database.py                # SQLite schema initialization and CRUD queries
├── requirements.txt           # Python dependencies
├── README.md                  # Full project documentation
├── .gitignore                 # Excludes venv, uploads, results, .db, .pt weights
│
├── video_processor/
│   ├── __init__.py
│   ├── processor.py           # Streaming video reader, interval sampler, top-K ranker
│   ├── detector.py            # YOLOv8 Nano person detector & Haar face-region detector
│   └── quality_analyzer.py    # Laplacian sharpness, brightness, 0-100 scoring formula
│
├── templates/
│   ├── base.html              # Shared sidebar shell & ethical disclaimer footer
│   ├── index.html             # Landing page
│   ├── dashboard.html         # Overview metrics & recent analyses
│   ├── upload.html            # Drag-and-drop CCTV upload & settings form
│   ├── results.html           # Candidate-frame gallery, metrics, and report exports
│   ├── history.html           # Full SQLite analysis history
│   └── error.html             # User-friendly error page
│
├── static/
│   ├── css/style.css          # Dark-navy fintech dashboard styling
│   ├── js/script.js           # Dropzone, validation, processing modal, gallery toggle
│   └── images/
│
├── tests/
│   └── test_app.py            # Automated unit & integration tests
│
├── uploads/                   # Private uploaded CCTV videos (git-ignored)
├── results/                   # Extracted candidate frames (git-ignored)
└── instance/                  # SQLite database storage (git-ignored)
```

---

## 6. Installation & Execution (Windows PowerShell)

### Prerequisites
- Python 3.10+ installed on Windows
- Visual Studio Code (recommended)
- Internet connection on first run (only needed once to install pip packages and download `yolov8n.pt`)

### Step-by-Step Setup

1. Open the project folder in **Visual Studio Code**, then open a **PowerShell** terminal (`Ctrl + ~`).
2. Create a virtual environment:
   ```powershell
   python -m venv venv
   ```
3. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   > **If PowerShell blocks script activation** with an execution policy error, run:
   > ```powershell
   > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   > ```
   > Then run `.\venv\Scripts\Activate.ps1` again.
4. Install all required packages:
   ```powershell
   pip install -r requirements.txt
   ```
5. Start the Flask application:
   ```powershell
   python app.py
   ```
6. Open your web browser and go to:
   ```
   http://127.0.0.1:5000
   ```

> **Note on YOLOv8 Model Download:** On the first video analysis, Ultralytics automatically downloads `yolov8n.pt` (~6 MB). An internet connection is required for that first download unless `yolov8n.pt` is already placed in the project root.

---

## 7. AI & Computer Vision Explanation

### Video Processing (`video_processor/processor.py`)
- Opens the uploaded video with `cv2.VideoCapture`.
- Validates stream dimensions, FPS, and readable frames.
- Calculates `step_frames = round(fps * sampling_interval)` and uses `cap.grab()` to skip non-sampled frames so the entire video is never loaded into RAM.

### YOLOv8 Nano Person Detection (`video_processor/detector.py`)
- Loads `yolov8n.pt` (lightweight model suited for CPU inference).
- Filters predictions strictly to COCO class `0` (`person`).
- Records bounding-box coordinates `[x1, y1, x2, y2]` and confidence scores, and draws boxes only onto a separate annotated preview image.

### Face-Like Region Detection (`video_processor/detector.py`)
- Uses OpenCV's `haarcascade_frontalface_default.xml` on histogram-equalized grayscale frames.
- Records rectangular bounding boxes `[x, y, w, h]` and relative area ratios.
- **Strictly non-identifying:** No facial embeddings, database comparisons, or identity predictions are performed.

### Image-Quality Analysis (`video_processor/quality_analyzer.py`)
1. **Sharpness (Variance of Laplacian):** `cv2.Laplacian(gray, cv2.CV_64F).var()` measures edge crispness. Higher numbers mean sharper frames.
2. **Brightness (Grayscale Mean):** Mean pixel intensity from `0` (pitch black) to `255` (pure white). Balanced mid-tones near `128` score highest.
3. **Dimensions:** Frame width and height in pixels.
4. **Subject Counts:** Person count and face-like region count.

### Candidate-Frame Scoring Formula (0–100)
Each metric is normalised into `[0.0, 1.0]` and combined with configurable weights in `config.py`:

```
Candidate Score = 100 × (
    0.30 × Person_Presence_Norm
  + 0.25 × Face_Region_Visibility_Norm
  + 0.20 × Sharpness_Norm
  + 0.15 × Brightness_Exposure_Norm
  + 0.10 × Face_Region_Size_Norm
)
```

Where:
- `Person_Presence_Norm` = `0.70 + 0.30 × max_confidence` if `person_count > 0` else `0`
- `Face_Region_Visibility_Norm` = `0.75 + 0.25 × min(face_count, 2) / 2` if `face_count > 0` else `0`
- `Sharpness_Norm` = `min(1.0, sharpness / 300.0)`
- `Brightness_Exposure_Norm` = `max(0.0, 1.0 - |brightness - 128.0| / 128.0)`
- `Face_Region_Size_Norm` = `min(1.0, max_face_area_ratio / 0.04)`

---

## 8. Database & Report Generation

### SQLite Tables (`database.py`)
- **`analyses`**: Stores `job_id`, `atm_id`, `transaction_reference`, `transaction_datetime`, `video_start_datetime`, `video_filename`, `video_duration`, `video_fps`, `video_resolution`, `sampling_interval`, `frames_processed`, `people_detected`, `face_regions_detected`, `candidate_count`, `status`, `status_message`, and `created_at`.
- **`candidate_frames`**: Stores `job_id`, `rank_order`, `frame_index`, `timestamp`, `timestamp_formatted`, `image_path`, `annotated_image_path`, `person_count`, `face_region_count`, `sharpness`, `brightness`, `width`, `height`, `person_confidence_max`, `face_area_ratio`, and `ranking_score`.

### Reports
- **CSV (`/download/<job_id>/csv`)**: Tabular list of ranked frames, timestamps, counts, quality metrics, and image paths.
- **JSON (`/download/<job_id>/json`)**: Structured report containing case metadata, video metadata, scoring weights, disclaimer, and candidate-frame details.

---

## 9. Testing Instructions

Run the automated test suite (uses synthetic OpenCV test videos so no private footage is required):

```powershell
python -m unittest discover -s tests -v
```

### Manual Test Checklist
1. Open `http://127.0.0.1:5000` and verify the Landing page and Disclaimer.
2. Click **Get Started** -> verify Dashboard overview cards load.
3. Click **Upload CCTV Video** -> test uploading an invalid `.txt` file (should show validation error).
4. Upload a corrupted `.mp4` file (should return an understandable error without crashing).
5. Upload a valid synthetic/authorised `.mp4` video with ATM ID and 2s sampling interval.
6. Verify `/results/<job_id>` displays summary metrics, ranked candidate cards, and Annotated/Original toggle.
7. Download both CSV and JSON reports and confirm values match the UI.
8. Open `/history` and confirm the completed job appears and links back to its results.

---

## 10. Troubleshooting

- **`python` command not found or opens Microsoft Store:** Disable Windows App Execution Aliases for `python.exe` or use `py -m venv venv`.
- **PowerShell `Activate.ps1` cannot be loaded:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
- **YOLO model download fails:** Ensure internet connectivity on first run, or manually place `yolov8n.pt` in the `ATM-Vision` root folder.
- **No face-like regions detected:** Overhead ATM cameras or hats/masks often prevent frontal Haar Cascade detections. Person detection and quality ranking still work normally.

---

## 11. Privacy Limitations & Future Improvements

### Current Prototype Scope & Limitations
- This prototype runs locally without user login, encryption-at-rest, or role-based access control.
- **Production Deployment Requirements:** Authentication, HTTPS/TLS, encrypted video storage, role-based access control (RBAC), immutable audit logging, and automated evidence-retention/deletion policies.
- Processing is synchronous per request; long 1080p videos on CPU take proportionally longer (an indeterminate loading indicator is displayed without fabricated percentages).

### Future Improvements
- Asynchronous background job queue (e.g., Celery/Redis) with real frame-by-frame Server-Sent Events progress.
- Multi-angle / profile face-region cascade support alongside frontal cascade.
- Optional tamper/occlusion alerts (e.g., sudden camera blackout detection).
- Automated PDF case brief export with chain-of-custody hashes (SHA-256).

---

## 12. Pushing to GitHub

1. Initialize Git in the project folder (if not already initialized):
   ```powershell
   git init
   ```
2. Check status to confirm `venv/`, `uploads/*`, `results/*`, `*.pt`, and `instance/*.db` are ignored:
   ```powershell
   git status
   ```
3. Commit and push to your GitHub repository:
   ```powershell
   git add .
   git commit -m "Initial commit: ATM Vision AI-assisted CCTV evidence analysis system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ATM-Vision.git
   git push -u origin main
   ```
