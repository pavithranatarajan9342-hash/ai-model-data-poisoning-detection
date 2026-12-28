import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_or_create_secret_key() -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    key_file = BASE_DIR / ".secret_key"
    if key_file.exists():
        content = key_file.read_text(encoding="utf-8").strip()
        if len(content) >= 32:
            return content
    generated = secrets.token_hex(32)
    try:
        key_file.write_text(generated, encoding="utf-8")
    except OSError:
        pass
    return generated


class Config:
    APP_NAME = "AI Model Data Poisoning Detection"
    SECRET_KEY = _load_or_create_secret_key()

    # Directories
    BASE_DIR = BASE_DIR
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    REPORT_FOLDER = BASE_DIR / "reports"
    SAMPLE_DATASET_FOLDER = BASE_DIR / "dataset"
    DATABASE_PATH = BASE_DIR / "data_poisoning_detection.db"

    # Security & Upload limits
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB
    ALLOWED_EXTENSIONS = {"csv"}
    MAX_ROWS_ALLOWED = 50000
    MAX_COLUMNS_ALLOWED = 150
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 4  # 4 hours

    # Default admin bootstrap (override with env vars in production)
    DEFAULT_ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
    DEFAULT_ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@aidpd.local")
    DEFAULT_ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "Admin@12345")

    # Detection engine thresholds
    Z_SCORE_THRESHOLD = 3.0
    IQR_MULTIPLIER = 1.5
    RARE_CATEGORY_THRESHOLD = 0.01  # < 1% frequency
    SUSPICIOUS_SCORE_THRESHOLD = 45.0
    HIGH_RISK_PCT = 15.0
    MEDIUM_RISK_PCT = 5.0

    # Explainable fusion weights (sum to 1.0)
    WEIGHTS_WITH_TARGET = {
        "statistical": 0.20,
        "isolation_forest": 0.20,
        "lof": 0.15,
        "label_inconsistency": 0.25,
        "duplicate_unusual": 0.15,
        "consensus": 0.05,
    }

    WEIGHTS_NO_TARGET = {
        "statistical": 0.28,
        "isolation_forest": 0.27,
        "lof": 0.20,
        "duplicate_unusual": 0.20,
        "consensus": 0.05,
    }

    SCIENTIFIC_DISCLAIMER = (
        "Statistical and Machine Learning anomaly detection identifies suspicious, "
        "abnormal, or inconsistent patterns in a dataset. It cannot independently "
        "prove malicious data poisoning; all flagged records require human review."
    )

    @classmethod
    def ensure_directories(cls) -> None:
        cls.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.SAMPLE_DATASET_FOLDER.mkdir(parents=True, exist_ok=True)
