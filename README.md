# AI Model Data Poisoning Detection

A complete, real-time, database-backed Cybersecurity Web Application built with **Flask**, **Scikit-learn**, **Pandas/NumPy**, **SQLite**, **Bootstrap 5**, **Chart.js**, and **ReportLab**.

> **Scientific Disclaimer:** Statistical and Machine Learning anomaly detection identifies suspicious, abnormal, or inconsistent patterns in a dataset. It cannot independently prove malicious data poisoning; all flagged records require human review.

---

## Features

1. **User Authentication (`login.html`, `register.html`)**: Secure Werkzeug password hashing, session management, CSRF tokens, and role-based access (`user` / `admin`).
2. **Real-Time Security Dashboard (`dashboard.html`)**: Live SQLite statistics (datasets analysed, records processed, suspicious counts, integrity status), interactive Chart.js charts, and recent analysis history.
3. **Secure Dataset Upload & Preview (`upload.html`, `preview.html`)**: Validates `.csv` extension, size cap (10 MB), encoding, and row/column limits using `secure_filename` + randomized filenames. Built-in sample dataset loaders included.
4. **Dataset Preprocessing & Analysis (`analysis.html`)**: Handles missing values, detects duplicate rows and invalid mixed data types, profiles numeric/categorical columns.
5. **6-Technique Explainable Detection Engine (`detection/`)**:
   - Statistical Outliers (Z-score & IQR)
   - Isolation Forest anomaly detection
   - Local Outlier Factor (LOF)
   - Label Inconsistency Analysis (conflicting duplicates, k-NN disagreement, class-conditional outliers)
   - Duplicate & Unusual Record Analysis (exact bursts, rare categories, invalid values)
   - Feature Distribution Analysis (skewness, kurtosis, tails, histograms)
6. **Detection Results & Human Review (`results.html`)**: Low/Medium/High Risk classification, searchable/filterable record table with clear human-readable explanations, and human-in-the-loop review checkboxes (never auto-deletes records).
7. **Leakage-Free ML Evaluation (`evaluation.html`)**: Splits train/test **before** scaling or filtering; compares Baseline vs. User-Approved Filtered models on the exact same untouched holdout test set (Accuracy, Precision, Recall, F1-score, Confusion Matrix).
8. **Report Generation (`reports.html`)**: Downloadable **PDF** (ReportLab) and formula-safe **CSV** reports.
9. **Admin Panel (`admin.html`)**: System KPIs, user management, uploaded dataset management, and audit logs.

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic test datasets (already included in dataset/)
python tests\generate_samples.py

# 4. Run the automated test suite
python -m pytest tests\test_app.py -v

# 5. Start the web application
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Default Admin Account (Local Dev Only)
- **Username:** `admin`
- **Email:** `admin@aidpd.local`
- **Password:** `Admin@12345`

*(Override via environment variables `ADMIN_USERNAME`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, and `FLASK_SECRET_KEY` before deploying outside local development.)*
