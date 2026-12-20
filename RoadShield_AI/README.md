# RoadShield AI – Smart Road Hazard Detection and Early-Warning System

> **Hackathon Theme:** Protecting Two-Wheeler Riders and Pedestrians

RoadShield AI is a full-stack web application built with **Flask, SQLite, Bootstrap 5, Leaflet.js, OpenStreetMap, Chart.js, and Python computer vision (OpenCV / NumPy / SciPy / Scikit-learn / Ultralytics YOLO)** to detect, report, map, and warn riders and pedestrians about dangerous road hazards:

- **Potholes**
- **Road Debris**
- **Waterlogging**
- **Damaged Road Surfaces**

---

## Honest AI & Safety Policy

- **Zero fake accuracy values.** Zero random predictions.
- Out of the box, no external road-hazard dataset weights (`model/best.pt` or `model/hazard_classifier.joblib`) are bundled inside this ZIP archive. Therefore, the app automatically runs in **clearly labeled Demonstration Mode** using deterministic computer-vision heuristics (color, edge density, dark-blob segmentation, smooth-reflection analysis) and displays a `"DEMONSTRATION MODE (Heuristic CV — Not Trained AI)"` banner on results and annotated images.
- When you download a real publicly available, appropriately licensed dataset (e.g., **RDD2022** under CC BY-SA 4.0 or **EDK-Earth** under CC BY 4.0) and run `train_model.py`, RoadShield AI automatically upgrades to **real YOLOv8/YOLOv11 object detection** or a **real Scikit-learn trained classifier**, evaluating strictly on a held-out test split and writing genuine metrics to `model/evaluation_metrics.json`.
- **Safety Disclaimer:** Alerts are informational only for situational awareness and **never guarantee road safety**. Always ride and walk attentively.

---

## Project Modules

| Module | Route | Features |
| :--- | :--- | :--- |
| **Landing Page** | `/` | Hero showcase, 4 hazard categories, live DB stats, honest AI & safety disclosure |
| **1. Authentication** | `/register`, `/login`, `/logout` | Account creation, Werkzeug password hashing, Flask-Login sessions, CSRF protection |
| **2. User Dashboard** | `/dashboard` | KPI cards, Chart.js bar & doughnut charts, high-risk zone summary, recent reports |
| **3. AI Road Hazard Detection** | `/detect` | Upload road images or click demo samples, bounding-box annotation, category & score breakdown |
| **4. GPS Location** | `/report`, `/map`, `/alerts` | Browser Geolocation API with permission, interactive pin-picker fallback |
| **5. Hazard Reporting** | `/report`, `/my-reports`, `/reports/<id>` | Photo upload, category/severity confirmation, optional auto AI scan, side-by-side detail view |
| **6. Interactive Hazard Map** | `/map` | Leaflet.js + OpenStreetMap, severity-colored pins, popups with photos, live filters |
| **7. Nearby Hazard Alerts** | `/alerts` | Haversine distance radar, urgency ranking (Urgent/Warning/Caution), prominent safety disclaimer |
| **8. Admin Dashboard** | `/admin` | Role-protected console to search, filter, verify, reject, resolve, edit, or delete reports |

---

## Quick Start (Beginner-Friendly Guide)

### 1. Prerequisites
- **Python 3.10+** installed (check with `python --version`)

### 2. Extract the ZIP & Open Terminal
Open a terminal (PowerShell / Command Prompt / Terminal) inside the `RoadShield_AI` folder:

```bash
cd RoadShield_AI
```

### 3. Create a Virtual Environment (Recommended)
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Seed the Database (Optional — also runs automatically on first launch)
```bash
python seed_db.py
```

### 6. Run the Application
```bash
python app.py
```
Open your browser and visit: **http://127.0.0.1:5000**

---

## Demo Login Accounts

| Role | Email | Password |
| :--- | :--- | :--- |
| **Admin** | `admin@roadshield.ai` | `Admin@123` |
| **Rider (User)** | `rider@roadshield.ai` | `Rider@123` |

*(You can also register a brand-new account from `/register`.)*

---

## Training a Real AI Model (Optional Upgrade)

See [`dataset/README.md`](dataset/README.md) and [`model/README.md`](model/README.md) for dataset sources and licenses.

### Option A: Train YOLOv8 / YOLOv11 Object Detection
1. Install optional ML packages (uncomment in `requirements.txt`):
   ```bash
   pip install opencv-python-headless ultralytics torch torchvision
   ```
2. Download **RDD2022** (CC BY-SA 4.0) from https://github.com/sekilab/RoadDamageDetector or https://doi.org/10.6084/m9.figshare.21431547
3. Convert annotations and create strict 70% / 15% / 15% train/val/test splits:
   ```bash
   python train_model.py --mode prepare-rdd --source /path/to/RDD2022/India/train
   ```
4. Train and evaluate on the held-out test set:
   ```bash
   python train_model.py --mode yolo --model yolov8n.pt --epochs 50 --imgsz 640
   ```
   This saves `model/best.pt` and real **Precision, Recall, mAP@0.5, mAP@0.5:0.95** to `model/evaluation_metrics.json`. Restart `app.py` and RoadShield AI automatically switches to **YOLO Object Detection**!

### Option B: Train Scikit-learn Image-Feature Classifier
1. Organize real labeled images into `dataset/classification/<class_name>/`:
   `pothole/`, `debris/`, `waterlogging/`, `damaged_road/`
2. Run:
   ```bash
   python train_model.py --mode sklearn --data-dir dataset/classification
   ```
   This performs a stratified 70% / 15% / 15% split, saves `model/hazard_classifier.joblib`, and writes real **test accuracy, precision, recall, F1, and confusion matrix** to `model/evaluation_metrics.json`.

---

## REST API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/model-status` | Returns active detection tier & real evaluation metrics (if trained) |
| `GET` | `/api/stats` | Returns live SQLite dashboard counts & chart breakdowns |
| `GET` | `/api/hazards` | Returns filtered hazards (`?category=&severity=&status=`) |
| `GET` | `/api/alerts/nearby` | Returns Haversine-ranked warnings (`?lat=&lng=&radius=`) |
| `POST` | `/api/detect` | Runs image analysis on uploaded photo or demo sample (CSRF-protected) |

---

## Folder Structure

```text
RoadShield_AI/
├── app.py                     # Main Flask app & all routes / APIs
├── config.py                  # Configuration & domain constants
├── requirements.txt           # Core + optional ML dependencies
├── seed_db.py                 # Seeds demo users, sample images & hazards
├── train_model.py             # Real YOLO + Scikit-learn training & evaluation
├── README.md                  # Documentation & beginner setup guide
├── database/
│   ├── __init__.py
│   ├── db.py                  # SQLAlchemy models (User, HazardReport)
│   └── roadshield.db          # SQLite database (auto-created & seeded)
├── dataset/
│   ├── README.md              # Public dataset links & licenses
│   ├── data.yaml              # YOLO dataset config
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── model/
│   ├── README.md              # Tiered model hierarchy & honesty policy
│   └── model_info.json        # Active model metadata
├── utils/
│   ├── __init__.py
│   ├── detector.py            # Tiered detector (YOLO -> Sklearn -> Demo CV)
│   ├── geo.py                 # Haversine distance & alert level logic
│   ├── image_features.py      # Shared OpenCV/NumPy CV feature extractor
│   ├── sample_generator.py    # Creates watermarked synthetic UI test images
│   └── validators.py          # Safe upload & coordinate validation
├── templates/                 # Jinja2 + Bootstrap 5 responsive pages
│   ├── base.html
│   ├── landing.html
│   ├── dashboard.html
│   ├── detect.html
│   ├── report.html
│   ├── report_detail.html
│   ├── my_reports.html
│   ├── map.html
│   ├── alerts.html
│   ├── auth/{login,register}.html
│   ├── admin/dashboard.html
│   └── errors/{403,404,500}.html
└── static/
    ├── css/style.css          # Dark navy & cyan design system
    ├── js/{main,dashboard,detect,map,alerts}.js
    ├── images/{hero-road.svg, samples/}
    └── uploads/{originals, annotated}/
```

---

## Security & Production Notes
- Set a strong environment variable `ROADSHIELD_SECRET_KEY` before deploying publicly.
- Disable Flask `debug=True` and serve via `gunicorn "app:app"` in production.
- Password hashing uses Werkzeug secure hashing; all state-changing forms and AJAX `POST /api/detect` calls are CSRF-protected.
- Uploaded files are verified as genuine images via Pillow, resized, renamed with UUIDs, and stored safely under `static/uploads/`.
