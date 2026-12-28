"""Automated tests for AI Model Data Poisoning Detection."""

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from app import create_app
from config import Config
from detection.model_evaluation import evaluate_before_after
from detection.risk_scoring import run_full_detection
from tests.generate_samples import generate_clean_dataset, generate_modified_dataset


@pytest.fixture()
def test_client(tmp_path):
    db_file = tmp_path / "test.db"
    uploads = tmp_path / "uploads"
    reports = tmp_path / "reports"
    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "DATABASE_PATH": str(db_file),
            "UPLOAD_FOLDER": str(uploads),
            "REPORT_FOLDER": str(reports),
        }
    )
    with app.test_client() as client:
        yield client, app


def _login(client, identifier, password):
    return client.post(
        "/login",
        data={"identifier": identifier, "password": password},
        follow_redirects=True,
    )


def test_auth_register_login_and_rbac(test_client):
    client, _ = test_client
    # Unauthenticated redirect
    resp = client.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.location

    # Register normal user
    r = client.post(
        "/register",
        data={
            "username": "alice",
            "email": "alice@example.edu",
            "password": "StrongPassword123",
            "confirm_password": "StrongPassword123",
        },
        follow_redirects=True,
    )
    assert r.status_code == 200
    assert b"Account created successfully" in r.data

    # Duplicate rejected
    r_dup = client.post(
        "/register",
        data={
            "username": "alice",
            "email": "alice2@example.edu",
            "password": "StrongPassword123",
            "confirm_password": "StrongPassword123",
        },
    )
    assert r_dup.status_code == 409

    # Login as normal user -> admin denied
    r_in = _login(client, "alice", "StrongPassword123")
    assert b"Welcome back, alice" in r_in.data
    r_adm = client.get("/admin", follow_redirects=True)
    assert b"Administrator access is required" in r_adm.data

    # Logout and login as admin
    client.post("/logout", follow_redirects=True)
    _login(client, Config.DEFAULT_ADMIN_USERNAME, Config.DEFAULT_ADMIN_PASSWORD)
    r_adm_ok = client.get("/admin")
    assert r_adm_ok.status_code == 200
    assert b"User Accounts Management" in r_adm_ok.data


def test_upload_validation_and_end_to_end_pipeline(test_client):
    client, _ = test_client
    _login(client, Config.DEFAULT_ADMIN_USERNAME, Config.DEFAULT_ADMIN_PASSWORD)

    # Reject non-CSV extension
    r_bad = client.post(
        "/upload",
        data={"dataset_file": (io.BytesIO(b"print('hi')"), "malware.py")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Only .csv datasets are permitted" in r_bad.data

    # Upload synthetic modified dataset
    clean_df = generate_clean_dataset(n_rows=200, seed=10)
    mod_df = generate_modified_dataset(clean_df, seed=20)
    csv_bytes = mod_df.to_csv(index=False).encode("utf-8")

    r_up = client.post(
        "/upload",
        data={"dataset_file": (io.BytesIO(csv_bytes), "modified_test.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_up.status_code == 200
    assert b"Dataset Preview" in r_up.data

    # Run detection on dataset #1
    r_an = client.post(
        "/analysis/1",
        data={"target_column": "label", "missing_strategy": "median_mode"},
        follow_redirects=True,
    )
    assert r_an.status_code == 200
    assert b"Detection Results" in r_an.data
    assert b"Suspicious Records" in r_an.data

    # Approve high/critical exclusions (human-in-the-loop)
    r_rev = client.post(
        "/results/1/review",
        data={"action": "approve_high"},
        follow_redirects=True,
    )
    assert r_rev.status_code == 200

    # Run leakage-free evaluation
    r_ev = client.post(
        "/evaluation/1",
        data={"target_column": "label", "model_name": "random_forest", "test_size": "0.25"},
        follow_redirects=True,
    )
    assert r_ev.status_code == 200
    assert b"Before vs. After Filtering Metrics" in r_ev.data

    # Generate PDF and CSV reports
    r_pdf = client.post("/reports/generate/1/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.data[:4] == b"%PDF"

    r_csv = client.post("/reports/generate/1/csv")
    assert r_csv.status_code == 200
    assert b"AI Model Data Poisoning Detection" in r_csv.data

    # Dashboard JSON stats reflects real DB state
    r_api = client.get("/api/stats")
    assert r_api.status_code == 200
    stats = json.loads(r_api.data)
    assert stats["total_analyses"] == 1
    assert stats["suspicious_records"] > 0


def test_detection_separates_clean_vs_modified():
    clean_df = generate_clean_dataset(n_rows=400, seed=42)
    mod_df = generate_modified_dataset(clean_df, seed=99)

    clean_res = run_full_detection(clean_df, target_column="label")
    mod_res = run_full_detection(mod_df, target_column="label")

    assert mod_res["suspicious_records"] > clean_res["suspicious_records"]
    assert mod_res["suspicious_pct"] > clean_res["suspicious_pct"]
    assert mod_res["summary"]["label_conflicts"] > 0
    assert mod_res["risk_level"] in ("Medium Risk", "High Risk")
    assert clean_res["risk_level"] in ("Low Risk", "Medium Risk")


def test_leakage_free_evaluation_keeps_test_set_intact():
    clean_df = generate_clean_dataset(n_rows=300, seed=7)
    mod_df = generate_modified_dataset(clean_df, seed=11)
    det_res = run_full_detection(mod_df, target_column="label")
    exclude_ids = {r["row_index"] for r in det_res["flagged_rows"] if r["suspicious_score"] >= 65}

    eval_res = evaluate_before_after(
        df=mod_df,
        target_column="label",
        approved_exclude_indices=exclude_ids,
        model_name="random_forest",
        test_size=0.25,
    )
    # Confusion matrices must sum to exact same untouched test count
    base_total = sum(sum(r) for r in eval_res["baseline_cm"])
    filt_total = sum(sum(r) for r in eval_res["filtered_cm"])
    assert base_total == filt_total == eval_res["test_count"]
    assert eval_res["filtered_train_count"] == eval_res["train_count"] - eval_res["excluded_count"]
