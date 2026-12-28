import json
import re
import secrets
import shutil
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Optional

from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename

import database as db
from config import Config
from detection.model_evaluation import evaluate_before_after
from detection.preprocessing import (
    ALLOWED_MISSING_STRATEGIES,
    profile_dataset,
    safe_read_csv,
)
from detection.report_generator import generate_csv_report, generate_pdf_report
from detection.risk_scoring import run_full_detection


EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
        if "DATABASE_PATH" in test_config:
            Config.DATABASE_PATH = Path(test_config["DATABASE_PATH"])
        if "UPLOAD_FOLDER" in test_config:
            Config.UPLOAD_FOLDER = Path(test_config["UPLOAD_FOLDER"])
        if "REPORT_FOLDER" in test_config:
            Config.REPORT_FOLDER = Path(test_config["REPORT_FOLDER"])

    Config.ensure_directories()
    db.init_db()

    # -------------------- Security helpers & hooks --------------------

    def get_csrf_token() -> str:
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_hex(24)
        return session["_csrf_token"]

    def validate_csrf() -> bool:
        token = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        expected = session.get("_csrf_token")
        return bool(token and expected and secrets.compare_digest(token, expected))

    @app.before_request
    def load_current_user():
        g.user = None
        uid = session.get("user_id")
        if uid is not None:
            user = db.get_user_by_id(uid)
            if user and user["is_active"]:
                g.user = user
            else:
                session.clear()

        if request.method in ("POST", "PUT", "DELETE") and app.config.get("WTF_CSRF_ENABLED", True):
            if not validate_csrf():
                flash("Your security session token expired. Please try again.", "warning")
                return redirect(request.referrer or url_for("login"))

    @app.after_request
    def apply_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.context_processor
    def inject_globals():
        return {
            "APP_NAME": Config.APP_NAME,
            "SCIENTIFIC_DISCLAIMER": Config.SCIENTIFIC_DISCLAIMER,
            "csrf_token": get_csrf_token(),
            "current_user": g.user,
        }

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                flash("Please sign in to access that page.", "info")
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                return redirect(url_for("login"))
            if g.user["role"] != "admin":
                flash("Administrator access is required.", "danger")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)
        return wrapped

    def _can_access_record(owner_id: int) -> bool:
        return g.user is not None and (g.user["role"] == "admin" or g.user["id"] == owner_id)

    def _safe_resolve_under(base_dir: Path, filename: str) -> Path:
        base = base_dir.resolve()
        candidate = (base / filename).resolve()
        if base not in candidate.parents and candidate != base:
            abort(403)
        return candidate

    def _allowed_file(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS

    def _human_size(num_bytes: int) -> str:
        val = float(num_bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if val < 1024.0:
                return f"{val:.1f} {unit}"
            val /= 1024.0
        return f"{val:.1f} TB"

    app.jinja_env.filters["human_size"] = _human_size

    # -------------------- Error Handlers --------------------

    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(413)
    def handle_file_too_large(_err):
        flash("File exceeds the maximum allowed upload size of 10 MB.", "danger")
        return redirect(url_for("upload"))

    @app.route("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith(("/static/", "/api/", "/favicon.ico", "/.well-known/")):
            return ("Not Found", 404)
        if g.user:
            flash("The requested resource was not found.", "warning")
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.errorhandler(500)
    def handle_server_error(_err):
        flash("An unexpected server error occurred. Please try again safely.", "danger")
        return redirect(url_for("dashboard") if g.user else url_for("login"))

    # -------------------- Authentication Routes --------------------

    @app.route("/")
    def index():
        if g.user:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")
            if not identifier or not password:
                flash("Please enter both your username/email and password.", "danger")
                return render_template("login.html"), 400
            user = db.get_user_by_identifier(identifier)
            if not user or not check_password_hash(user["password_hash"], password):
                flash("Invalid credentials. Please verify and try again.", "danger")
                return render_template("login.html"), 401
            if not user["is_active"]:
                flash("This account has been deactivated by an administrator.", "danger")
                return render_template("login.html"), 403
            session.clear()
            session.permanent = True
            session["user_id"] = user["id"]
            session["_csrf_token"] = secrets.token_hex(24)
            db.update_last_login(user["id"])
            db.log_action(user["id"], "login", f"User {user['username']} signed in")
            flash(f"Welcome back, {user['username']}!", "success")
            next_url = request.args.get("next", "")
            if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                return redirect(next_url)
            return redirect(url_for("dashboard"))
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")

            if not USERNAME_REGEX.match(username):
                flash("Username must be 3–32 characters (letters, numbers, _, ., -).", "danger")
                return render_template("register.html"), 400
            if not EMAIL_REGEX.match(email):
                flash("Please provide a valid email address.", "danger")
                return render_template("register.html"), 400
            if len(password) < 8:
                flash("Password must be at least 8 characters long.", "danger")
                return render_template("register.html"), 400
            if password != confirm:
                flash("Passwords do not match.", "danger")
                return render_template("register.html"), 400
            if db.get_user_by_identifier(username) or db.get_user_by_identifier(email):
                flash("Username or email is already registered.", "danger")
                return render_template("register.html"), 409

            uid = db.create_user(username, email, password, role="user")
            db.log_action(uid, "register", f"Registered new user {username}")
            flash("Account created successfully! Please sign in.", "success")
            return redirect(url_for("login"))
        return render_template("register.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        if g.user:
            db.log_action(g.user["id"], "logout", f"User {g.user['username']} signed out")
        session.clear()
        flash("You have been safely signed out.", "info")
        return redirect(url_for("login"))

    # -------------------- Module 2: Dashboard --------------------

    @app.route("/dashboard")
    @login_required
    def dashboard():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        stats = db.get_dashboard_stats(scope_user)
        recent_analyses = db.list_analyses(scope_user, limit=8)

        # Build chart payloads from real database rows
        timeline_labels = []
        timeline_scores = []
        timeline_pcts = []
        detector_totals = {
            "Statistical": 0,
            "Isolation Forest": 0,
            "LOF": 0,
            "Label Analysis": 0,
            "Duplicate/Unusual": 0,
        }
        for row in reversed(list(recent_analyses)):
            timeline_labels.append(f"#{row['id']} {row['original_name'][:14]}")
            timeline_scores.append(row["overall_score"])
            timeline_pcts.append(row["suspicious_pct"])
            summary = json.loads(row["summary_json"])
            hits = summary.get("detector_hits", {})
            detector_totals["Statistical"] += int(hits.get("statistical", 0))
            detector_totals["Isolation Forest"] += int(hits.get("isolation_forest", 0))
            detector_totals["LOF"] += int(hits.get("lof", 0))
            detector_totals["Label Analysis"] += int(hits.get("label_inconsistency", 0))
            detector_totals["Duplicate/Unusual"] += int(hits.get("duplicate_unusual", 0))

        chart_data = {
            "timeline_labels": timeline_labels,
            "timeline_scores": timeline_scores,
            "timeline_pcts": timeline_pcts,
            "risk_labels": ["Low Risk", "Medium Risk", "High Risk"],
            "risk_counts": [
                stats["risk_counts"]["Low Risk"],
                stats["risk_counts"]["Medium Risk"],
                stats["risk_counts"]["High Risk"],
            ],
            "detector_labels": list(detector_totals.keys()),
            "detector_counts": list(detector_totals.values()),
            "normal_total": stats["normal_records"],
            "suspicious_total": stats["suspicious_records"],
        }

        return render_template(
            "dashboard.html",
            stats=stats,
            recent_analyses=recent_analyses,
            chart_data=chart_data,
        )

    # -------------------- Module 3: Dataset Upload --------------------

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload():
        if request.method == "POST":
            file = request.files.get("dataset_file")
            if not file or not file.filename:
                flash("Please choose a CSV file to upload.", "danger")
                return redirect(url_for("upload"))

            clean_orig = secure_filename(file.filename)
            if not clean_orig or not _allowed_file(clean_orig):
                flash("Invalid file type. Only .csv datasets are permitted.", "danger")
                return redirect(url_for("upload"))

            stored_name = f"{uuid.uuid4().hex}.csv"
            dest_path = _safe_resolve_under(Config.UPLOAD_FOLDER, stored_name)
            try:
                file.save(str(dest_path))
                file_size = dest_path.stat().st_size
                if file_size == 0:
                    dest_path.unlink(missing_ok=True)
                    flash("The uploaded CSV file is empty.", "danger")
                    return redirect(url_for("upload"))

                df = safe_read_csv(dest_path)
                schema = profile_dataset(df)
                dataset_id = db.create_dataset(
                    user_id=g.user["id"],
                    original_name=clean_orig,
                    stored_name=stored_name,
                    file_size=file_size,
                    row_count=schema["row_count"],
                    col_count=schema["col_count"],
                    missing_count=schema["missing_count"],
                    duplicate_count=schema["duplicate_count"],
                    target_column=schema.get("suggested_target"),
                    schema_info=schema,
                )
                db.log_action(g.user["id"], "upload_dataset", f"Uploaded {clean_orig} ({schema['row_count']} rows)")
                flash(f"Dataset '{clean_orig}' validated and loaded successfully.", "success")
                return redirect(url_for("preview", dataset_id=dataset_id))
            except Exception as exc:
                dest_path.unlink(missing_ok=True)
                flash(f"Upload failed validation: {exc}", "danger")
                return redirect(url_for("upload"))

        samples = []
        for fname, label, desc in [
            ("sample_clean.csv", "Clean Baseline Dataset", "Normal synthetic login risk dataset with consistent labels."),
            ("sample_modified.csv", "Modified Anomaly Test Dataset", "Controlled dataset with duplicates, outliers, conflicting & flipped labels."),
        ]:
            sp = Config.SAMPLE_DATASET_FOLDER / fname
            if sp.exists():
                samples.append({"filename": fname, "label": label, "description": desc, "size": sp.stat().st_size})

        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        recent_datasets = db.list_datasets(scope_user)[:6]
        return render_template("upload.html", samples=samples, recent_datasets=recent_datasets)

    @app.route("/upload/sample/<filename>", methods=["POST"])
    @login_required
    def load_sample_dataset(filename: str):
        allowed_samples = {"sample_clean.csv", "sample_modified.csv"}
        if filename not in allowed_samples:
            flash("Invalid sample dataset requested.", "danger")
            return redirect(url_for("upload"))
        src = _safe_resolve_under(Config.SAMPLE_DATASET_FOLDER, filename)
        if not src.exists():
            flash("Sample dataset file is not available.", "danger")
            return redirect(url_for("upload"))

        stored_name = f"{uuid.uuid4().hex}.csv"
        dest = _safe_resolve_under(Config.UPLOAD_FOLDER, stored_name)
        shutil.copyfile(src, dest)
        df = safe_read_csv(dest)
        schema = profile_dataset(df)
        dataset_id = db.create_dataset(
            user_id=g.user["id"],
            original_name=filename,
            stored_name=stored_name,
            file_size=dest.stat().st_size,
            row_count=schema["row_count"],
            col_count=schema["col_count"],
            missing_count=schema["missing_count"],
            duplicate_count=schema["duplicate_count"],
            target_column=schema.get("suggested_target"),
            schema_info=schema,
        )
        db.log_action(g.user["id"], "load_sample", f"Loaded sample {filename}")
        flash(f"Loaded sample dataset '{filename}' for analysis.", "success")
        return redirect(url_for("preview", dataset_id=dataset_id))

    # -------------------- Module 3/4: Preview & Preprocessing --------------------

    @app.route("/preview/<int:dataset_id>")
    @login_required
    def preview(dataset_id: int):
        ds = db.get_dataset(dataset_id)
        if not ds or not _can_access_record(ds["user_id"]):
            flash("Dataset not found or access denied.", "danger")
            return redirect(url_for("upload"))
        csv_path = _safe_resolve_under(Config.UPLOAD_FOLDER, ds["stored_name"])
        if not csv_path.exists():
            flash("Underlying dataset file is missing on server.", "danger")
            return redirect(url_for("upload"))

        df = safe_read_csv(csv_path)
        schema = json.loads(ds["schema_json"])
        preview_rows = df.head(25).fillna("NaN").to_dict(orient="records")
        columns = list(df.columns)
        return render_template(
            "preview.html",
            dataset=ds,
            schema=schema,
            columns=columns,
            preview_rows=preview_rows,
        )

    # -------------------- Module 4 & 5: Analysis Execution --------------------

    @app.route("/analysis")
    @login_required
    def analysis_index():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        datasets = db.list_datasets(scope_user)
        if datasets:
            return redirect(url_for("analysis", dataset_id=datasets[0]["id"]))
        flash("Upload a dataset first to start preprocessing and anomaly detection.", "info")
        return redirect(url_for("upload"))

    @app.route("/analysis/<int:dataset_id>", methods=["GET", "POST"])
    @login_required
    def analysis(dataset_id: int):
        ds = db.get_dataset(dataset_id)
        if not ds or not _can_access_record(ds["user_id"]):
            flash("Dataset not found or access denied.", "danger")
            return redirect(url_for("upload"))
        csv_path = _safe_resolve_under(Config.UPLOAD_FOLDER, ds["stored_name"])
        if not csv_path.exists():
            flash("Dataset file missing on server.", "danger")
            return redirect(url_for("upload"))

        schema = json.loads(ds["schema_json"])
        if request.method == "POST":
            target_col = request.form.get("target_column", "").strip() or None
            missing_strategy = request.form.get("missing_strategy", "median_mode").strip()
            if missing_strategy not in ALLOWED_MISSING_STRATEGIES:
                missing_strategy = "median_mode"

            try:
                df = safe_read_csv(csv_path)
                if target_col and target_col not in df.columns:
                    target_col = None

                result = run_full_detection(
                    df=df,
                    target_column=target_col,
                    missing_strategy=missing_strategy,
                )
                analysis_id = db.create_analysis(
                    dataset_id=ds["id"],
                    user_id=g.user["id"],
                    missing_strategy=result["missing_strategy"],
                    target_column=result["target_column"],
                    total_records=result["total_records"],
                    normal_records=result["normal_records"],
                    suspicious_records=result["suspicious_records"],
                    suspicious_pct=result["suspicious_pct"],
                    risk_level=result["risk_level"],
                    overall_score=result["overall_score"],
                    summary=result["summary"],
                    distribution=result["distribution"],
                    flagged_rows=result["flagged_rows"],
                )
                db.log_action(
                    g.user["id"],
                    "run_analysis",
                    f"Analysis #{analysis_id} on {ds['original_name']}: {result['suspicious_records']} flagged ({result['risk_level']})",
                )
                flash(
                    f"Detection complete: {result['suspicious_records']} suspicious record(s) identified ({result['risk_level']}).",
                    "success",
                )
                return redirect(url_for("results", analysis_id=analysis_id))
            except Exception as exc:
                flash(f"Detection engine error: {exc}", "danger")
                return redirect(url_for("analysis", dataset_id=dataset_id))

        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        datasets = db.list_datasets(scope_user)
        return render_template("analysis.html", dataset=ds, schema=schema, datasets=datasets)

    # -------------------- Module 6: Detection Results --------------------

    @app.route("/results")
    @login_required
    def results_index():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        analyses = db.list_analyses(scope_user, limit=1)
        if analyses:
            return redirect(url_for("results", analysis_id=analyses[0]["id"]))
        flash("No completed analyses yet. Upload and analyze a dataset first.", "info")
        return redirect(url_for("upload"))

    @app.route("/results/<int:analysis_id>")
    @login_required
    def results(analysis_id: int):
        analysis_row = db.get_analysis(analysis_id)
        if not analysis_row or not _can_access_record(analysis_row["user_id"]):
            flash("Analysis report not found or access denied.", "danger")
            return redirect(url_for("dashboard"))

        search = request.args.get("search", "").strip()
        severity = request.args.get("severity", "").strip()
        decision = request.args.get("decision", "").strip()
        detector = request.args.get("detector", "").strip()

        flagged_raw = db.get_flagged_records(
            analysis_id=analysis_id,
            search=search,
            severity=severity,
            decision=decision,
            detector=detector,
            limit=300,
        )
        flagged = []
        for r in flagged_raw:
            flagged.append(
                {
                    "id": r["id"],
                    "row_index": r["row_index"],
                    "suspicious_score": r["suspicious_score"],
                    "severity": r["severity"],
                    "detectors": json.loads(r["detectors_json"]),
                    "reasons_text": r["reasons_text"],
                    "record": json.loads(r["record_json"]),
                    "user_decision": r["user_decision"],
                }
            )

        summary = json.loads(analysis_row["summary_json"])
        distribution = json.loads(analysis_row["distribution_json"])
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        all_analyses = db.list_analyses(scope_user, limit=15)

        all_flagged = db.get_flagged_records(analysis_id=analysis_id)
        decision_counts = {"pending": 0, "approved_exclude": 0, "keep": 0}
        for fr in all_flagged:
            decision_counts[fr["user_decision"]] = decision_counts.get(fr["user_decision"], 0) + 1

        return render_template(
            "results.html",
            analysis=analysis_row,
            summary=summary,
            distribution=distribution,
            flagged=flagged,
            decision_counts=decision_counts,
            all_analyses=all_analyses,
            filters={"search": search, "severity": severity, "decision": decision, "detector": detector},
        )

    @app.route("/results/<int:analysis_id>/review", methods=["POST"])
    @login_required
    def review_flagged(analysis_id: int):
        analysis_row = db.get_analysis(analysis_id)
        if not analysis_row or not _can_access_record(analysis_row["user_id"]):
            flash("Access denied.", "danger")
            return redirect(url_for("dashboard"))

        action = request.form.get("action", "")
        selected_ids = request.form.getlist("record_ids")

        if action == "approve_selected":
            updated = db.update_flagged_decisions(analysis_id, selected_ids, "approved_exclude")
            flash(f"Marked {updated} selected record(s) for exclusion during model evaluation.", "success")
        elif action == "keep_selected":
            updated = db.update_flagged_decisions(analysis_id, selected_ids, "keep")
            flash(f"Marked {updated} selected record(s) to keep.", "info")
        elif action == "approve_high":
            updated = db.bulk_update_flagged_decision(analysis_id, "approved_exclude", min_score=65.0)
            flash(f"Approved exclusion for {updated} High/Critical risk flagged record(s).", "success")
        elif action == "approve_all":
            updated = db.bulk_update_flagged_decision(analysis_id, "approved_exclude", min_score=0.0)
            flash(f"Approved exclusion for all {updated} flagged record(s).", "warning")
        elif action == "reset_all":
            updated = db.bulk_update_flagged_decision(analysis_id, "pending", min_score=0.0)
            flash(f"Reset review decision to pending for {updated} record(s).", "info")
        else:
            flash("No valid review action selected.", "warning")

        db.log_action(g.user["id"], "review_records", f"Analysis #{analysis_id} action={action}")
        return redirect(url_for("results", analysis_id=analysis_id))

    # -------------------- Module 7: ML Model Evaluation --------------------

    @app.route("/evaluation")
    @login_required
    def evaluation_index():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        analyses = db.list_analyses(scope_user, limit=1)
        if analyses:
            return redirect(url_for("evaluation", analysis_id=analyses[0]["id"]))
        flash("Run a dataset analysis before evaluating an ML model.", "info")
        return redirect(url_for("upload"))

    @app.route("/evaluation/<int:analysis_id>", methods=["GET", "POST"])
    @login_required
    def evaluation(analysis_id: int):
        analysis_row = db.get_analysis(analysis_id)
        if not analysis_row or not _can_access_record(analysis_row["user_id"]):
            flash("Analysis not found or access denied.", "danger")
            return redirect(url_for("dashboard"))

        schema = json.loads(analysis_row["schema_json"])
        all_columns = [c["name"] for c in schema.get("columns", [])]
        approved_rows = db.get_flagged_records(analysis_id, decision="approved_exclude")
        all_flagged = db.get_flagged_records(analysis_id)

        if request.method == "POST":
            target_col = request.form.get("target_column", "").strip()
            model_name = request.form.get("model_name", "random_forest").strip()
            try:
                test_size = float(request.form.get("test_size", "0.25"))
                test_size = min(0.4, max(0.15, test_size))
            except ValueError:
                test_size = 0.25

            csv_path = _safe_resolve_under(Config.UPLOAD_FOLDER, analysis_row["stored_name"])
            if not csv_path.exists():
                flash("Dataset file missing on server.", "danger")
                return redirect(url_for("evaluation", analysis_id=analysis_id))

            try:
                df = safe_read_csv(csv_path)
                exclude_indices = {int(r["row_index"]) for r in approved_rows}
                res = evaluate_before_after(
                    df=df,
                    target_column=target_col,
                    approved_exclude_indices=exclude_indices,
                    model_name=model_name,
                    test_size=test_size,
                )
                db.create_evaluation(
                    analysis_id=analysis_id,
                    model_name=res["model_name"],
                    target_column=res["target_column"],
                    test_size=res["test_size"],
                    train_count=res["train_count"],
                    test_count=res["test_count"],
                    excluded_count=res["excluded_count"],
                    baseline_metrics=res["baseline_metrics"],
                    filtered_metrics=res["filtered_metrics"],
                    baseline_cm=res["baseline_cm"],
                    filtered_cm=res["filtered_cm"],
                    labels=res["labels"],
                )
                db.log_action(
                    g.user["id"],
                    "evaluate_model",
                    f"Evaluated {res['model_name']} on analysis #{analysis_id} (excluded={res['excluded_count']})",
                )
                flash("Baseline vs. Filtered model evaluation completed without data leakage.", "success")
            except Exception as exc:
                flash(f"Model evaluation could not complete: {exc}", "danger")
            return redirect(url_for("evaluation", analysis_id=analysis_id))

        eval_row = db.get_latest_evaluation(analysis_id)
        eval_data = None
        if eval_row:
            eval_data = {
                "model_name": eval_row["model_name"],
                "target_column": eval_row["target_column"],
                "test_size": eval_row["test_size"],
                "train_count": eval_row["train_count"],
                "test_count": eval_row["test_count"],
                "excluded_count": eval_row["excluded_count"],
                "baseline": json.loads(eval_row["baseline_metrics_json"]),
                "filtered": json.loads(eval_row["filtered_metrics_json"]),
                "baseline_cm": json.loads(eval_row["baseline_cm_json"]),
                "filtered_cm": json.loads(eval_row["filtered_cm_json"]),
                "labels": json.loads(eval_row["labels_json"]),
                "created_at": eval_row["created_at"],
            }

        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        all_analyses = db.list_analyses(scope_user, limit=15)
        return render_template(
            "evaluation.html",
            analysis=analysis_row,
            all_columns=all_columns,
            approved_count=len(approved_rows),
            flagged_count=len(all_flagged),
            eval_data=eval_data,
            all_analyses=all_analyses,
        )

    # -------------------- Module 9: Reports --------------------

    @app.route("/reports")
    @login_required
    def reports():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        analyses = db.list_analyses(scope_user)
        generated_reports = db.list_reports(scope_user)
        return render_template("reports.html", analyses=analyses, reports=generated_reports)

    @app.route("/reports/generate/<int:analysis_id>/<report_type>", methods=["POST"])
    @login_required
    def generate_report(analysis_id: int, report_type: str):
        if report_type not in ("pdf", "csv"):
            flash("Invalid report format requested.", "danger")
            return redirect(url_for("reports"))
        analysis_row = db.get_analysis(analysis_id)
        if not analysis_row or not _can_access_record(analysis_row["user_id"]):
            flash("Analysis not found or access denied.", "danger")
            return redirect(url_for("reports"))

        flagged_rows = [dict(r) for r in db.get_flagged_records(analysis_id)]
        eval_row = db.get_latest_evaluation(analysis_id)
        eval_dict = dict(eval_row) if eval_row else None
        analysis_dict = dict(analysis_row)

        fname = f"aidpd_report_{analysis_id}_{uuid.uuid4().hex[:8]}.{report_type}"
        out_path = _safe_resolve_under(Config.REPORT_FOLDER, fname)

        try:
            if report_type == "pdf":
                generate_pdf_report(out_path, analysis_dict, flagged_rows, eval_dict)
            else:
                generate_csv_report(out_path, analysis_dict, flagged_rows, eval_dict)

            report_id = db.create_report(analysis_id, g.user["id"], report_type, fname)
            db.log_action(g.user["id"], "generate_report", f"Generated {report_type.upper()} report #{report_id}")
            return send_file(
                str(out_path),
                as_attachment=True,
                download_name=f"AI_Data_Poisoning_Report_Analysis_{analysis_id}.{report_type}",
            )
        except Exception as exc:
            flash(f"Failed to generate report: {exc}", "danger")
            return redirect(url_for("reports"))

    @app.route("/reports/download/<int:report_id>")
    @login_required
    def download_report(report_id: int):
        rep = db.get_report(report_id)
        if not rep or not _can_access_record(rep["user_id"]):
            flash("Report not found or access denied.", "danger")
            return redirect(url_for("reports"))
        fpath = _safe_resolve_under(Config.REPORT_FOLDER, rep["file_name"])
        if not fpath.exists():
            flash("Report file no longer exists on disk.", "warning")
            return redirect(url_for("reports"))
        return send_file(
            str(fpath),
            as_attachment=True,
            download_name=f"AI_Data_Poisoning_Report_{rep['id']}.{rep['report_type']}",
        )

    # -------------------- Module 8: Admin Dashboard --------------------

    @app.route("/admin")
    @admin_required
    def admin():
        stats = db.get_dashboard_stats(user_id=None)
        users = db.list_all_users()
        datasets = db.list_datasets(user_id=None)
        analyses = db.list_analyses(user_id=None, limit=50)
        return render_template(
            "admin.html",
            stats=stats,
            users=users,
            datasets=datasets,
            analyses=analyses,
        )

    @app.route("/admin/user/<int:user_id>/toggle", methods=["POST"])
    @admin_required
    def admin_toggle_user(user_id: int):
        if user_id == g.user["id"]:
            flash("You cannot deactivate your own admin account.", "warning")
            return redirect(url_for("admin"))
        target = db.get_user_by_id(user_id)
        if not target:
            flash("User not found.", "danger")
            return redirect(url_for("admin"))
        new_state = 0 if target["is_active"] else 1
        db.toggle_user_active(user_id, new_state)
        db.log_action(g.user["id"], "admin_toggle_user", f"Set {target['username']} active={new_state}")
        flash(f"Updated status for '{target['username']}'.", "success")
        return redirect(url_for("admin"))

    @app.route("/admin/user/<int:user_id>/role", methods=["POST"])
    @admin_required
    def admin_change_role(user_id: int):
        if user_id == g.user["id"]:
            flash("You cannot remove your own administrator role.", "warning")
            return redirect(url_for("admin"))
        target = db.get_user_by_id(user_id)
        if not target:
            flash("User not found.", "danger")
            return redirect(url_for("admin"))
        new_role = "user" if target["role"] == "admin" else "admin"
        db.update_user_role(user_id, new_role)
        db.log_action(g.user["id"], "admin_change_role", f"Changed {target['username']} role to {new_role}")
        flash(f"Updated role for '{target['username']}' to {new_role}.", "success")
        return redirect(url_for("admin"))

    @app.route("/admin/dataset/<int:dataset_id>/delete", methods=["POST"])
    @admin_required
    def admin_delete_dataset(dataset_id: int):
        stored_name = db.delete_dataset_record(dataset_id)
        if stored_name:
            try:
                fpath = _safe_resolve_under(Config.UPLOAD_FOLDER, stored_name)
                fpath.unlink(missing_ok=True)
            except Exception:
                pass
            db.log_action(g.user["id"], "admin_delete_dataset", f"Deleted dataset #{dataset_id}")
            flash(f"Dataset #{dataset_id} and linked records removed.", "success")
        else:
            flash("Dataset not found.", "warning")
        return redirect(url_for("admin"))

    # -------------------- Lightweight JSON API --------------------

    @app.route("/api/stats")
    @login_required
    def api_stats():
        scope_user = None if g.user["role"] == "admin" else g.user["id"]
        stats = db.get_dashboard_stats(scope_user)
        stats.pop("audit_logs", None)
        return jsonify(stats)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
