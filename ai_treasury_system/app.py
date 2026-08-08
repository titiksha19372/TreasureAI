import io
import os
import sys
import json
import traceback
import math
from datetime import datetime
from functools import wraps, lru_cache

import numpy as np
import pandas as pd

from flask import (Flask, render_template, jsonify, request,
                   redirect, url_for, flash, abort, send_file)
from flask.json.provider import DefaultJSONProvider
from flask_sqlalchemy import SQLAlchemy
from jinja2 import TemplateNotFound
from flask_login import (LoginManager, UserMixin, login_user,
                         logout_user, current_user, login_required)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

# ── Import AI pipeline ──────────────────────────────────────────────────────
try:
    from main import run_all
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    print("WARNING: main.py not found — AI pipeline disabled")

# ════════════════════════════════════════════════════════════════════════════
# JSON PROVIDER — patches Flask's JSON globally
# ════════════════════════════════════════════════════════════════════════════

def safe_val(v, default=None):
    """Return None (not NaN) for any null-like value. Optimized version."""
    if v is None or v != v:  # v != v catches NaN
        return default
    if isinstance(v, float) and math.isinf(v):
        return default
    return v

def clean_json_data(obj):
    """Recursively replace NaN/Inf with None. Handles all types efficiently."""
    if isinstance(obj, dict):
        return {k: clean_json_data(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_json_data(i) for i in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, np.floating):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return clean_json_data(obj.tolist())
    elif obj is None:
        return None
    elif isinstance(obj, str):
        return obj
    else:
        # Catch-all for anything else (Decimal, etc.)
        try:
            if pd.isna(obj):
                return None
        except Exception:
            pass
        return obj


def _safe_numeric(series):
    return pd.to_numeric(series, errors='coerce')


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        if isinstance(value, str) and not value.strip():
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_data_quality_report(df):
    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    completeness = round((1 - (missing_cells / max(total_rows * max(total_columns, 1), 1))) * 100, 2)

    missing_by_column = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count:
            missing_by_column.append({
                "column": col,
                "missing_count": missing_count,
                "missing_pct": round((missing_count / max(total_rows, 1)) * 100, 2),
            })
    missing_by_column.sort(key=lambda item: item["missing_count"], reverse=True)

    numeric_summary = []
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    for col in numeric_df.columns[:8]:
        series = numeric_df[col].dropna()
        if series.empty:
            continue
        numeric_summary.append({
            "column": col,
            "mean": round(_safe_float(series.mean()), 2),
            "min": round(_safe_float(series.min()), 2),
            "max": round(_safe_float(series.max()), 2),
        })

    sections = {}
    if 'source_table' in df.columns:
        sections = {str(k): int(v) for k, v in df['source_table'].astype(str).value_counts().to_dict().items()}

    issues = []
    if duplicate_rows:
        issues.append({
            "severity": "medium",
            "title": "Duplicate rows detected",
            "detail": f"{duplicate_rows} rows are exact duplicates and may skew metrics.",
        })
    for item in missing_by_column[:3]:
        if item["missing_pct"] >= 10:
            issues.append({
                "severity": "medium" if item["missing_pct"] < 25 else "high",
                "title": f"Missing values in {item['column']}",
                "detail": f"{item['missing_pct']}% of rows are empty in this column.",
            })
    if not issues:
        issues.append({
            "severity": "low",
            "title": "Data quality checks passed",
            "detail": "No major completeness or duplication issues were found.",
        })

    return {
        "overview": {
            "rows": total_rows,
            "columns": total_columns,
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
            "completeness_pct": completeness,
        },
        "sections": sections,
        "missing_by_column": missing_by_column[:8],
        "numeric_summary": numeric_summary,
        "issues": issues[:6],
    }


def build_alert_center(df, ai_results):
    alerts = []
    ai_map = {item.get("module"): item for item in ai_results or []}

    fraud = ai_map.get("Fraud & Anomaly Detection", {})
    fraud_cases = int(fraud.get("detected_fraud_cases", 0) or 0)
    if fraud_cases:
        alerts.append({
            "severity": "high",
            "title": "Fraud cases flagged",
            "meta": f"{fraud_cases} transactions require review",
            "description": "Isolation Forest + XGBoost marked these transactions as suspicious.",
        })

    compliance = ai_map.get("Compliance Monitoring", {})
    high_risk_txns = int(compliance.get("high_risk_transactions", 0) or 0)
    if high_risk_txns:
        alerts.append({
            "severity": "medium",
            "title": "Compliance review queue",
            "meta": f"{high_risk_txns} high-risk transactions",
            "description": "Rule-based checks found transactions with elevated compliance risk.",
        })

    risk = ai_map.get("Risk Scoring", {})
    top_feature = risk.get("top_feature")
    if top_feature:
        alerts.append({
            "severity": "low",
            "title": "Primary risk driver identified",
            "meta": str(top_feature).replace("_", " ").title(),
            "description": "The current portfolio risk model is most sensitive to this feature.",
        })

    if 'source_table' in df.columns and 'amount' in df.columns:
        txn_df = df[df['source_table'].astype(str) == 'transactions'].copy()
        if not txn_df.empty:
            amounts = _safe_numeric(txn_df['amount']).dropna()
            if not amounts.empty:
                threshold = amounts.quantile(0.95)
                count = int((amounts >= threshold).sum())
                alerts.append({
                    "severity": "medium",
                    "title": "Large-value transaction concentration",
                    "meta": f"{count} transactions above the 95th percentile",
                    "description": "High-value payments may need treasury and compliance sign-off.",
                })

    return alerts[:6]


def build_scenario_simulator(df, ai_results):
    tx_df = df[df['source_table'].astype(str) == 'transactions'].copy() if 'source_table' in df.columns else df.copy()
    cf_df = df[df['source_table'].astype(str) == 'cash_flow'].copy() if 'source_table' in df.columns else pd.DataFrame()

    base_outflow = _safe_float(_safe_numeric(tx_df.get('amount', pd.Series(dtype=float))).fillna(0).sum()) if not tx_df.empty else 0.0
    base_flagged = 0.0
    if not tx_df.empty and 'is_fraud' in tx_df.columns and 'amount' in tx_df.columns:
        fraud_mask = _safe_numeric(tx_df['is_fraud']).fillna(0) > 0
        base_flagged = _safe_float(_safe_numeric(tx_df.loc[fraud_mask, 'amount']).fillna(0).sum())

    cash_actual = _safe_float(_safe_numeric(cf_df.get('actual', pd.Series(dtype=float))).fillna(0).sum()) if not cf_df.empty else 0.0
    avg_daily_cash = _safe_float(_safe_numeric(cf_df.get('actual', pd.Series(dtype=float))).fillna(0).mean()) if not cf_df.empty else 0.0
    base_net = round(cash_actual - base_outflow, 2)
    liquidity_buffer = round(max(cash_actual, 0) / max(avg_daily_cash, 1), 1) if avg_daily_cash else 0.0

    risk_score = 40.0
    for item in ai_results or []:
        risk_score += _safe_float(item.get("accuracy", 0)) * 5
    risk_score = round(min(risk_score, 85.0), 1)

    def scenario(name, outflow_shock, fraud_multiplier):
        shocked_outflow = base_outflow * (1 + outflow_shock / 100)
        fraud_impact = base_flagged * max(fraud_multiplier - 1, 0)
        projected_net = round(cash_actual - shocked_outflow - fraud_impact, 2)
        projected_risk = round(min(100, risk_score + outflow_shock * 0.6 + max(fraud_multiplier - 1, 0) * 18), 1)
        projected_buffer = round(max(0, liquidity_buffer - outflow_shock * 0.15), 1)
        return {
            "name": name,
            "outflow_shock_pct": outflow_shock,
            "fraud_multiplier": fraud_multiplier,
            "projected_net_position": projected_net,
            "projected_risk_score": projected_risk,
            "liquidity_buffer_days": projected_buffer,
        }

    return {
        "base": {
            "cash_inflow": round(cash_actual, 2),
            "cash_outflow": round(base_outflow, 2),
            "flagged_exposure": round(base_flagged, 2),
            "net_position": base_net,
            "liquidity_buffer_days": liquidity_buffer,
            "risk_score": risk_score,
        },
        "presets": [
            scenario("Mild stress", 10, 1.1),
            scenario("Moderate stress", 20, 1.25),
            scenario("Severe stress", 35, 1.5),
        ],
    }


def build_explainable_ai_panel(df, ai_results):
    explanations = []
    ai_map = {item.get("module"): item for item in ai_results or []}

    risk = ai_map.get("Risk Scoring")
    if risk:
        importances = risk.get("feature_importances", {}) or {}
        top_drivers = [
            {"feature": str(k).replace("_", " ").title(), "weight": _safe_float(v)}
            for k, v in sorted(importances.items(), key=lambda item: item[1], reverse=True)[:5]
        ]
        explanations.append({
            "module": "Risk Scoring",
            "headline": f"Primary driver: {str(risk.get('top_feature', 'n/a')).replace('_', ' ').title()}",
            "summary": "Portfolio risk is being driven most strongly by the highest-importance scoring features.",
            "drivers": top_drivers,
        })

    compliance = ai_map.get("Compliance Monitoring")
    if compliance:
        top_issues = compliance.get("top_compliance_issues", []) or []
        explanations.append({
            "module": "Compliance Monitoring",
            "headline": f"Compliance rate: {round(_safe_float(compliance.get('compliance_rate', 0)) * 100, 1)}%",
            "summary": "The rule engine is prioritizing the most frequent compliance issue categories.",
            "drivers": [
                {"feature": str(issue[0]).replace("_", " ").title(), "weight": int(issue[1])}
                for issue in top_issues[:4]
            ],
        })

    cash = ai_map.get("Cash Flow Forecasting")
    if cash:
        trend = "Upward" if (cash.get("y_pred_sample") or [0])[-1] >= (cash.get("y_pred_sample") or [0])[0] else "Downward"
        explanations.append({
            "module": "Cash Flow Forecasting",
            "headline": f"Forecast trend: {trend}",
            "summary": f"Model error is approximately {cash.get('mae_pct', 0)}% of mean cash flow over the tested window.",
            "drivers": [
                {"feature": "MAE %", "weight": _safe_float(cash.get("mae_pct", 0))},
                {"feature": "Test Window", "weight": int(cash.get("test_size", 0))},
            ],
        })

    if not explanations and 'source_table' in df.columns:
        explanations.append({
            "module": "Dataset Overview",
            "headline": "Combined treasury dataset detected",
            "summary": "The upload contains multiple section types that can feed forecasting, fraud, risk, and expense models.",
            "drivers": [
                {"feature": str(k).title(), "weight": int(v)}
                for k, v in df['source_table'].astype(str).value_counts().head(4).to_dict().items()
            ],
        })

    return explanations[:4]

class UpdatedJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        return super().dumps(clean_json_data(obj), **kwargs)

    def loads(self, s, **kwargs):
        return super().loads(s, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# APP CONFIG
# ════════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
app.json = UpdatedJSONProvider(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Performance optimizations
app.config['SECRET_KEY']                  = 'treasureai-secret-2026'
app.config['SQLALCHEMY_DATABASE_URI']     = f'sqlite:///{os.path.join(INSTANCE_DIR, "db.sqlite")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'pool_pre_ping': True,
    'pool_recycle': 300,
}
app.config['UPLOAD_FOLDER']              = UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH']         = 16 * 1024 * 1024   # 16 MB
app.config['SEND_FILE_MAX_AGE_DEFAULT']  = 31536000  # Cache static files for 1 year

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

os.makedirs(INSTANCE_DIR, exist_ok=True)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please sign in to access TreasureAI.'


# ════════════════════════════════════════════════════════════════════════════
# DATABASE MODELS
# ════════════════════════════════════════════════════════════════════════════

class User(UserMixin, db.Model):
    __tablename__ = 'user'
    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(100), unique=True, nullable=False)
    email      = db.Column(db.String(100), unique=True, nullable=False)
    full_name  = db.Column(db.String(100))
    password   = db.Column(db.String(200), nullable=False)
    role       = db.Column(db.String(20), default='analyst')
    department = db.Column(db.String(100))
    created_at = db.Column(db.String(50))
    last_login = db.Column(db.String(50))
    is_active  = db.Column(db.Integer, default=1)


class Transaction(db.Model):
    __tablename__ = 'transactions'
    id                = db.Column(db.Integer, primary_key=True)
    txn_id            = db.Column(db.String(50), unique=True)
    amount            = db.Column(db.Float)
    txn_type          = db.Column(db.String(20))
    department        = db.Column(db.String(100))
    counterparty      = db.Column(db.String(100))
    hour              = db.Column(db.Integer)
    day_of_week       = db.Column(db.Integer)
    location_risk     = db.Column(db.Float)
    velocity_score    = db.Column(db.Float)
    counterparty_risk = db.Column(db.Float)
    anomaly_score     = db.Column(db.Float)
    is_fraud          = db.Column(db.Integer, default=0)
    status            = db.Column(db.String(20), default='NORMAL')
    category          = db.Column(db.String(50))
    description       = db.Column(db.Text)
    created_at        = db.Column(db.String(50))


class CashFlow(db.Model):
    __tablename__ = 'cash_flow'
    id          = db.Column(db.Integer, primary_key=True)
    date        = db.Column(db.String(20))
    actual      = db.Column(db.Float)
    forecast    = db.Column(db.Float)
    lower_bound = db.Column(db.Float)
    upper_bound = db.Column(db.Float)
    mae_pct     = db.Column(db.Float)
    trend       = db.Column(db.String(10))


class FraudAlert(db.Model):
    __tablename__ = 'fraud_alerts'
    id            = db.Column(db.Integer, primary_key=True)
    txn_id        = db.Column(db.String(50))
    alert_type    = db.Column(db.String(100))
    severity      = db.Column(db.String(20))
    anomaly_score = db.Column(db.Float)
    amount        = db.Column(db.Float)
    description   = db.Column(db.Text)
    status        = db.Column(db.String(20), default='OPEN')
    resolved_by   = db.Column(db.String(100))
    created_at    = db.Column(db.String(50))
    resolved_at   = db.Column(db.String(50))


class RiskPortfolio(db.Model):
    __tablename__ = 'risk_portfolio'
    id                   = db.Column(db.Integer, primary_key=True)
    portfolio_id         = db.Column(db.String(50), unique=True)
    liquidity_ratio      = db.Column(db.Float)
    counterparty_score   = db.Column(db.Float)
    market_volatility    = db.Column(db.Float)
    concentration_risk   = db.Column(db.Float)
    fx_exposure          = db.Column(db.Float)
    credit_rating_score  = db.Column(db.Float)
    transaction_velocity = db.Column(db.Float)
    risk_label           = db.Column(db.String(20))
    risk_score           = db.Column(db.Float)
    updated_at           = db.Column(db.String(50))


class Expense(db.Model):
    __tablename__ = 'expenses'
    id              = db.Column(db.Integer, primary_key=True)
    date            = db.Column(db.String(20))
    description     = db.Column(db.Text)
    department      = db.Column(db.String(100))
    amount          = db.Column(db.Float)
    category        = db.Column(db.String(50))
    budget_variance = db.Column(db.Float)
    approval_level  = db.Column(db.Integer)
    is_recurring    = db.Column(db.Integer)
    status          = db.Column(db.String(20), default='APPROVED')
    created_at      = db.Column(db.String(50))


class Terminal(db.Model):
    __tablename__ = 'terminals'
    id          = db.Column(db.Integer, primary_key=True)
    terminal_id = db.Column(db.String(50), unique=True)
    location    = db.Column(db.String(100))
    status      = db.Column(db.String(20))
    last_active = db.Column(db.String(50))
    ip_address  = db.Column(db.String(50))


class UploadHistory(db.Model):
    __tablename__ = 'upload_history'
    id                = db.Column(db.Integer, primary_key=True)
    filename          = db.Column(db.String(255), nullable=False)
    total_rows        = db.Column(db.Integer, default=0)
    total_columns     = db.Column(db.Integer, default=0)
    alert_count       = db.Column(db.Integer, default=0)
    mean_accuracy     = db.Column(db.Float, default=0.0)
    executive_summary = db.Column(db.Text)
    report_payload    = db.Column(db.Text)
    created_by        = db.Column(db.String(100))
    created_at        = db.Column(db.String(50))


class ThresholdSetting(db.Model):
    __tablename__ = 'threshold_settings'
    id         = db.Column(db.Integer, primary_key=True)
    key        = db.Column(db.String(100), unique=True, nullable=False)
    value      = db.Column(db.String(100), nullable=False)
    updated_by = db.Column(db.String(100))
    updated_at = db.Column(db.String(50))


class FraudInvestigation(db.Model):
    __tablename__ = 'fraud_investigations'
    id         = db.Column(db.Integer, primary_key=True)
    alert_id   = db.Column(db.Integer, unique=True, nullable=False)
    txn_id     = db.Column(db.String(50))
    status     = db.Column(db.String(20), default='OPEN')
    priority   = db.Column(db.String(20), default='MEDIUM')
    owner      = db.Column(db.String(100))
    notes      = db.Column(db.Text)
    updated_at = db.Column(db.String(50))


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def admin_required(f):
    """Decorator — restricts route to admin role only."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            abort(403)
        return f(*args, **kwargs)
    return decorated


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


DEFAULT_THRESHOLDS = {
    "fraud_anomaly_threshold": "0.75",
    "liquidity_buffer_min_days": "7",
    "compliance_review_threshold": "3",
    "high_value_transaction_amount": "500000",
}


def get_threshold_settings():
    settings = {item.key: item.value for item in ThresholdSetting.query.all()}
    merged = DEFAULT_THRESHOLDS.copy()
    merged.update(settings)
    return merged


def ensure_threshold_settings():
    created = False
    for key, value in DEFAULT_THRESHOLDS.items():
        if not ThresholdSetting.query.filter_by(key=key).first():
            db.session.add(ThresholdSetting(
                key=key,
                value=value,
                updated_by='system',
                updated_at=now_str(),
            ))
            created = True
    if created:
        db.session.commit()


def build_executive_summary(filename, df, ai_results, data_quality, alerts, scenario_simulator):
    ai_results = ai_results or []
    mean_accuracy = round(np.mean([_safe_float(item.get("accuracy", 0)) for item in ai_results]) * 100, 1) if ai_results else 0.0
    top_alert = alerts[0]["title"] if alerts else "No critical alerts were generated"
    top_module = max(ai_results, key=lambda item: _safe_float(item.get("accuracy", 0)), default={}).get("module", "N/A")
    completeness = _safe_float(data_quality.get("overview", {}).get("completeness_pct", 0))
    base_risk = _safe_float(scenario_simulator.get("base", {}).get("risk_score", 0))
    return (
        f"{filename} processed successfully with {len(df)} rows across {len(df.columns)} columns. "
        f"Data completeness is {completeness:.1f}% and the mean module accuracy is {mean_accuracy:.1f}%. "
        f"Top model performer: {top_module}. Primary alert: {top_alert}. "
        f"Current scenario risk score is {base_risk:.1f}, which can be stress-tested from the dashboard."
    )


def build_report_center(ai_results, data_quality, alerts, executive_summary):
    overview = data_quality.get("overview", {}) if isinstance(data_quality, dict) else {}
    return {
        "executive_summary": executive_summary,
        "report_cards": [
            {
                "title": "Executive Summary",
                "description": "Board-ready narrative generated from the latest upload.",
                "metric": executive_summary[:140] + ("..." if len(executive_summary) > 140 else ""),
            },
            {
                "title": "Model Performance",
                "description": "Average accuracy across enabled AI modules.",
                "metric": f"{round(np.mean([_safe_float(item.get('accuracy', 0)) for item in (ai_results or [])]) * 100, 1) if ai_results else 0}% mean accuracy",
            },
            {
                "title": "Data Quality",
                "description": "Quick view of dataset completeness and duplicates.",
                "metric": f"{overview.get('completeness_pct', 0)}% complete | {overview.get('duplicate_rows', 0)} duplicates",
            },
            {
                "title": "Risk & Alerts",
                "description": "Open warning count from the latest upload.",
                "metric": f"{len(alerts or [])} active alerts",
            },
        ],
    }


def generate_fraud_pdf(alerts):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            rightMargin=30, leftMargin=30,
                            topMargin=30, bottomMargin=18)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Fraud Highlight Report", styles['Title']))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Total highlighted fraud alerts: {len(alerts)}", styles['Heading3']))
    story.append(Spacer(1, 8))

    table_data = [["Txn ID", "Amount", "Severity", "Score", "Status", "Description"]]
    for alert in alerts:
        description = str(alert.description or '').replace('\n', ' ').strip()
        if len(description) > 90:
            description = description[:90].rstrip() + '...'
        table_data.append([
            str(alert.txn_id or ''),
            f"{safe_val(alert.amount, 0):,.2f}",
            str(alert.severity or ''),
            f"{safe_val(alert.anomaly_score, 0):.2f}",
            str(alert.status or ''),
            description,
        ])

    table = Table(table_data, colWidths=[70, 65, 65, 55, 70, 215])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2563eb')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (1, 1), (-2, -1), 'RIGHT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('INNERGRID', (0, 0), (-1, -1), 0.25, colors.gray),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.gray),
    ]))
    story.append(table)
    doc.build(story)
    buffer.seek(0)
    return buffer


def sync_uploaded_fraud_alerts(df, thresholds):
    if 'source_table' not in df.columns:
        return

    tx_df = df[df['source_table'].astype(str) == 'transactions'].copy()
    if tx_df.empty or 'txn_id' not in tx_df.columns:
        return

    anomaly_threshold = _safe_float(thresholds.get("fraud_anomaly_threshold", 0.75), 0.75)
    high_value_threshold = _safe_float(thresholds.get("high_value_transaction_amount", 500000), 500000)

    if 'anomaly_score' not in tx_df.columns:
        tx_df['anomaly_score'] = 0
    if 'amount' not in tx_df.columns:
        tx_df['amount'] = 0
    if 'is_fraud' not in tx_df.columns:
        tx_df['is_fraud'] = 0

    tx_df['anomaly_score_num'] = _safe_numeric(tx_df['anomaly_score']).fillna(0)
    tx_df['amount_num'] = _safe_numeric(tx_df['amount']).fillna(0)
    tx_df['is_fraud_num'] = _safe_numeric(tx_df['is_fraud']).fillna(0)

    flagged = tx_df[
        (tx_df['is_fraud_num'] > 0) |
        (tx_df['anomaly_score_num'] >= anomaly_threshold) |
        (tx_df['amount_num'] >= high_value_threshold)
    ].head(10)

    for _, row in flagged.iterrows():
        txn_id = str(row.get('txn_id') or '')
        if not txn_id:
            continue
        alert = FraudAlert.query.filter_by(txn_id=txn_id).order_by(FraudAlert.id.desc()).first()
        description = str(row.get('description') or 'Upload-triggered investigation alert')
        severity = 'HIGH' if row['amount_num'] >= high_value_threshold or row['anomaly_score_num'] >= 0.9 else 'MEDIUM'
        if alert:
            alert.alert_type = 'Upload Investigation'
            alert.severity = severity
            alert.anomaly_score = _safe_float(row['anomaly_score_num'])
            alert.amount = _safe_float(row['amount_num'])
            alert.description = description
            if alert.status == 'RESOLVED':
                alert.status = 'OPEN'
            alert.created_at = now_str()
        else:
            db.session.add(FraudAlert(
                txn_id=txn_id,
                alert_type='Upload Investigation',
                severity=severity,
                anomaly_score=_safe_float(row['anomaly_score_num']),
                amount=_safe_float(row['amount_num']),
                description=description,
                status='OPEN',
                created_at=now_str(),
            ))
    db.session.commit()


def persist_upload_history(filename, df, alerts, ai_results, executive_summary, report_center):
    history = UploadHistory(
        filename=filename,
        total_rows=int(len(df)),
        total_columns=int(len(df.columns)),
        alert_count=int(len(alerts or [])),
        mean_accuracy=round(np.mean([_safe_float(item.get("accuracy", 0)) for item in (ai_results or [])]), 4) if ai_results else 0.0,
        executive_summary=executive_summary,
        report_payload=json.dumps(clean_json_data(report_center)),
        created_by=getattr(current_user, 'username', 'system'),
        created_at=now_str(),
    )
    db.session.add(history)
    db.session.commit()
    return history


# ════════════════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if not username or not password:
            flash('Please enter both username and password.')
            return render_template('login.html')

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            login_user(user)
            user.last_login = now_str()
            db.session.commit()
            next_page = request.args.get('next')
            return redirect(next_page or url_for('index'))

        flash('Invalid username or password. Please try again.')

    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username   = request.form.get('username', '').strip()
        email      = request.form.get('email', '').strip()
        full_name  = request.form.get('full_name', '').strip()
        password   = request.form.get('password', '')
        confirm_pw = request.form.get('confirm_password', '')

        # Validations
        if not all([username, email, full_name, password]):
            flash('All fields are required.')
            return render_template('signup.html')

        if password != confirm_pw:
            flash('Passwords do not match.')
            return render_template('signup.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters.')
            return render_template('signup.html')

        if User.query.filter_by(username=username).first():
            flash('Username already exists. Please choose another.')
            return render_template('signup.html')

        if User.query.filter_by(email=email).first():
            flash('Email already registered. Please log in.')
            return render_template('signup.html')

        new_user = User(
            username   = username,
            email      = email,
            full_name  = full_name,
            password   = generate_password_hash(password, method='pbkdf2:sha256'),
            role       = 'analyst',
            department = 'Treasury',
            created_at = now_str(),
            last_login = now_str(),
        )
        db.session.add(new_user)
        db.session.commit()

        flash('Account created successfully! Please sign in.')
        return redirect(url_for('login'))

    return render_template('signup.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


# ════════════════════════════════════════════════════════════════════════════
# MAIN PAGES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/')
@login_required
def index():
    return render_template('index.html', user=current_user)


@app.route('/admin')
@login_required
@admin_required
def admin_panel():
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template('admin.html', users=users, user=current_user)


# ════════════════════════════════════════════════════════════════════════════
# API — DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/dashboard_data')
@login_required
def dashboard_data():
    try:
        # Optimized queries using SQL aggregation
        recent_txns = Transaction.query.order_by(Transaction.created_at.desc()).limit(10).all()
        cash_flow_data = CashFlow.query.order_by(CashFlow.date.asc()).limit(30).all()

        # Use SQL to count risk labels efficiently
        risk_counts = db.session.query(
            RiskPortfolio.risk_label,
            db.func.count(RiskPortfolio.id)
        ).group_by(RiskPortfolio.risk_label).all()

        risk_distribution = {label: count for label, count in risk_counts}

        # Single query for summary stats
        total_transactions = Transaction.query.count()
        flagged_transactions = Transaction.query.filter_by(is_fraud=1).count()
        open_alerts = FraudAlert.query.filter_by(status='OPEN').count()
        total_expenses = db.session.query(db.func.sum(Expense.amount)).scalar() or 0

        return jsonify(clean_json_data({
            "summary": {
                "total_transactions" : total_transactions,
                "flagged_transactions": flagged_transactions,
                "open_alerts"        : open_alerts,
                "total_expenses"     : round(total_expenses, 2),
                "risk_high"          : risk_distribution.get('HIGH', 0),
            },
            "transactions": [{
                "txn_id"    : t.txn_id,
                "amount"    : safe_val(t.amount, 0.0),
                "txn_type"  : safe_val(t.txn_type, ""),
                "status"    : t.status,
                "category"  : t.category,
                "department": t.department,
                "created_at": t.created_at,
            } for t in recent_txns],
            "cash_flow": [{
                "date"    : c.date,
                "actual"  : safe_val(c.actual, 0.0),
                "forecast": safe_val(c.forecast, 0.0),
            } for c in cash_flow_data],
            "risk_distribution": {
                "HIGH"  : risk_distribution.get('HIGH', 0),
                "MEDIUM": risk_distribution.get('MEDIUM', 0),
                "LOW"   : risk_distribution.get('LOW', 0),
            },
        }))
    except Exception as e:
        app.logger.error(f"Error in dashboard_data: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


# ════════════════════════════════════════════════════════════════════════════
# API — TRANSACTIONS
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/transactions')
@login_required
def get_transactions():
    page     = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    status   = request.args.get('status', None)
    dept     = request.args.get('department', None)

    query = Transaction.query
    if status:
        query = query.filter_by(status=status)
    if dept:
        query = query.filter_by(department=dept)

    total = query.count()
    txns  = query.order_by(Transaction.created_at.desc()) \
                 .offset((page - 1) * per_page).limit(per_page).all()

    return jsonify(clean_json_data({
        "total"   : total,
        "page"    : page,
        "per_page": per_page,
        "pages"   : (total + per_page - 1) // per_page,
        "data"    : [{
            "txn_id"          : t.txn_id,
            "amount"          : safe_val(t.amount, 0.0),
            "txn_type"        : safe_val(t.txn_type, ""),
            "department"      : t.department,
            "counterparty"    : t.counterparty,
            "anomaly_score"   : safe_val(t.anomaly_score, 0.0),
            "is_fraud"        : t.is_fraud,
            "status"          : t.status,
            "category"        : t.category,
            "description"     : t.description,
            "created_at"      : t.created_at,
        } for t in txns],
    }))


# ════════════════════════════════════════════════════════════════════════════
# API — FRAUD ALERTS
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/fraud_alerts')
@login_required
def get_fraud_alerts():
    severity = request.args.get('severity', None)
    status   = request.args.get('status', None)

    query = FraudAlert.query
    if severity:
        query = query.filter_by(severity=severity)
    if status:
        query = query.filter_by(status=status)

    alerts = query.order_by(FraudAlert.created_at.desc()).limit(50).all()

    return jsonify(clean_json_data([{
        "id"           : a.id,
        "txn_id"       : a.txn_id,
        "alert_type"   : a.alert_type,
        "severity"     : a.severity,
        "anomaly_score": safe_val(a.anomaly_score, 0.0),
        "amount"       : safe_val(a.amount, 0.0),
        "description"  : a.description,
        "status"       : a.status,
        "resolved_by"  : a.resolved_by,
        "created_at"   : a.created_at,
        "resolved_at"  : a.resolved_at,
    } for a in alerts]))


def get_transaction_for_alert(txn_id):
    if not txn_id:
        return None
    return Transaction.query.filter_by(txn_id=txn_id).first()


def build_fraud_alert_details(alert):
    thresholds = get_threshold_settings()
    anomaly_threshold = _safe_float(thresholds.get("fraud_anomaly_threshold", 0.75), 0.75)
    high_value_threshold = _safe_float(thresholds.get("high_value_transaction_amount", 500000), 500000)
    reasons = []

    if alert.alert_type:
        reasons.append(f"Alert type: {alert.alert_type}.")

    if alert.anomaly_score is not None and alert.anomaly_score >= anomaly_threshold:
        reasons.append(
            f"Anomaly score {alert.anomaly_score:.2f} exceeds the model threshold of {anomaly_threshold:.2f}."
        )

    if alert.amount is not None and alert.amount >= high_value_threshold:
        reasons.append(
            f"Transaction amount Rs{alert.amount:,.2f} exceeds the high-value threshold of Rs{high_value_threshold:,.2f}."
        )

    transaction = get_transaction_for_alert(alert.txn_id)
    tx_data = None
    if transaction:
        tx_data = {
            "txn_id": transaction.txn_id,
            "amount": safe_val(transaction.amount, 0.0),
            "status": transaction.status,
            "is_fraud": bool(transaction.is_fraud),
            "anomaly_score": safe_val(transaction.anomaly_score, 0.0),
            "location_risk": safe_val(transaction.location_risk, 0.0),
            "velocity_score": safe_val(transaction.velocity_score, 0.0),
            "counterparty_risk": safe_val(transaction.counterparty_risk, 0.0),
            "description": transaction.description,
        }

        if transaction.is_fraud:
            reasons.append("Transaction carries a fraud label in source data.")

        if transaction.status and transaction.status.upper() not in ("NORMAL", "APPROVED"):
            reasons.append(f"Transaction status '{transaction.status}' indicates abnormal processing.")

        if tx_data["location_risk"] >= 0.75:
            reasons.append("Location risk is elevated, suggesting a potentially suspicious destination.")
        if tx_data["velocity_score"] >= 0.75:
            reasons.append("Velocity score is high, indicating accelerated transaction activity.")
        if tx_data["counterparty_risk"] >= 0.75:
            reasons.append("Counterparty risk is high, pointing to a risky counterparty relationship.")

        if tx_data["anomaly_score"] >= anomaly_threshold and "Anomaly score" not in " ".join(reasons):
            reasons.append(
                f"Transaction anomaly score {tx_data['anomaly_score']:.2f} exceeds threshold {anomaly_threshold:.2f}."
            )

        if tx_data["description"]:
            text = str(tx_data["description"]).lower()
            suspicious_terms = ["suspicious", "fraud", "chargeback", "reversal", "unauthorized"]
            matched = [term for term in suspicious_terms if term in text]
            if matched:
                reasons.append(f"Transaction description contains suspicious terms: {', '.join(matched)}.")

    if not reasons:
        reasons.append(
            "The alert is based on automated rules and risk signals. Review the transaction features and audit trail for further context."
        )

    summary = " ".join(reasons[:2])
    return {
        "id": alert.id,
        "txn_id": alert.txn_id,
        "alert_type": alert.alert_type,
        "severity": alert.severity,
        "amount": safe_val(alert.amount, 0.0),
        "anomaly_score": safe_val(alert.anomaly_score, 0.0),
        "status": alert.status,
        "description": alert.description,
        "transaction": tx_data,
        "reason_summary": summary,
        "reason_details": reasons,
    }


@app.route('/api/fraud_alerts/<int:alert_id>/details')
@login_required
def get_fraud_alert_details(alert_id):
    alert = FraudAlert.query.get_or_404(alert_id)
    details = build_fraud_alert_details(alert)
    return jsonify(clean_json_data(details))


@app.route('/api/fraud_report_pdf')
@login_required
def get_fraud_report_pdf():
    alerts = FraudAlert.query.filter(FraudAlert.status != 'RESOLVED').order_by(FraudAlert.created_at.desc()).all()
    if not alerts:
        return jsonify({"status": "empty", "message": "No highlighted fraud alerts found."}), 404

    pdf_buffer = generate_fraud_pdf(alerts)
    return send_file(
        pdf_buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name='fraud_highlight_report.pdf'
    )


@app.route('/api/fraud_alerts/resolve/<int:alert_id>', methods=['POST'])
@login_required
def resolve_alert(alert_id):
    alert = FraudAlert.query.get_or_404(alert_id)

    if alert.status == 'RESOLVED':
        return jsonify({"status": "error", "message": "Alert already resolved"}), 400

    alert.status      = 'RESOLVED'
    alert.resolved_by = current_user.username
    alert.resolved_at = now_str()
    db.session.commit()

    return jsonify({
        "status" : "success",
        "message": f"Alert {alert_id} resolved by {current_user.username}",
    })


@app.route('/api/fraud_investigations')
@login_required
def get_fraud_investigations():
    alerts = FraudAlert.query.order_by(FraudAlert.created_at.desc()).limit(50).all()
    investigations = {item.alert_id: item for item in FraudInvestigation.query.all()}
    return jsonify(clean_json_data([{
        "alert_id": alert.id,
        "txn_id": alert.txn_id,
        "alert_type": alert.alert_type,
        "severity": alert.severity,
        "amount": safe_val(alert.amount, 0.0),
        "anomaly_score": safe_val(alert.anomaly_score, 0.0),
        "description": alert.description,
        "alert_status": alert.status,
        "investigation_status": investigations.get(alert.id).status if investigations.get(alert.id) else "OPEN",
        "priority": investigations.get(alert.id).priority if investigations.get(alert.id) else alert.severity,
        "owner": investigations.get(alert.id).owner if investigations.get(alert.id) else "",
        "notes": investigations.get(alert.id).notes if investigations.get(alert.id) else "",
        "updated_at": investigations.get(alert.id).updated_at if investigations.get(alert.id) else alert.created_at,
    } for alert in alerts]))


@app.route('/api/fraud_investigations/<int:alert_id>', methods=['POST'])
@login_required
def save_fraud_investigation(alert_id):
    alert = FraudAlert.query.get_or_404(alert_id)
    payload = request.get_json(silent=True) or {}
    investigation = FraudInvestigation.query.filter_by(alert_id=alert_id).first()
    if not investigation:
        investigation = FraudInvestigation(alert_id=alert_id, txn_id=alert.txn_id)
        db.session.add(investigation)

    investigation.status = payload.get('status', investigation.status or 'OPEN')
    investigation.priority = payload.get('priority', investigation.priority or 'MEDIUM')
    investigation.owner = payload.get('owner', current_user.username)
    investigation.notes = payload.get('notes', investigation.notes or '')
    investigation.updated_at = now_str()
    db.session.commit()

    return jsonify({"status": "success", "message": "Investigation updated"})


@app.route('/api/upload_history')
@login_required
def get_upload_history():
    history = UploadHistory.query.order_by(UploadHistory.id.desc()).limit(20).all()
    return jsonify(clean_json_data([{
        "id": item.id,
        "filename": item.filename,
        "total_rows": item.total_rows,
        "total_columns": item.total_columns,
        "alert_count": item.alert_count,
        "mean_accuracy": safe_val(item.mean_accuracy, 0.0),
        "executive_summary": item.executive_summary,
        "report_payload": json.loads(item.report_payload) if item.report_payload else {},
        "created_by": item.created_by,
        "created_at": item.created_at,
    } for item in history]))


@app.route('/api/reports/latest')
@login_required
def get_latest_report():
    latest = UploadHistory.query.order_by(UploadHistory.id.desc()).first()
    if not latest:
        return jsonify({"status": "empty", "message": "No reports generated yet"})
    return jsonify(clean_json_data({
        "status": "success",
        "id": latest.id,
        "filename": latest.filename,
        "executive_summary": latest.executive_summary,
        "report_payload": json.loads(latest.report_payload) if latest.report_payload else {},
        "created_at": latest.created_at,
    }))


@app.route('/api/admin/thresholds', methods=['GET', 'POST'])
@login_required
@admin_required
def manage_thresholds():
    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        for key, value in payload.items():
            setting = ThresholdSetting.query.filter_by(key=key).first()
            if not setting:
                setting = ThresholdSetting(key=key)
                db.session.add(setting)
            setting.value = str(value)
            setting.updated_by = current_user.username
            setting.updated_at = now_str()
        db.session.commit()
        return jsonify({"status": "success", "message": "Thresholds updated"})

    ensure_threshold_settings()
    settings = ThresholdSetting.query.order_by(ThresholdSetting.key.asc()).all()
    return jsonify(clean_json_data([{
        "key": item.key,
        "value": item.value,
        "updated_by": item.updated_by,
        "updated_at": item.updated_at,
    } for item in settings]))


# ════════════════════════════════════════════════════════════════════════════
# API — RISK PORTFOLIO
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/risk_portfolio')
@login_required
def get_risk():
    label = request.args.get('label', None)
    query = RiskPortfolio.query
    if label:
        query = query.filter_by(risk_label=label.upper())

    portfolios = query.order_by(RiskPortfolio.risk_score.desc()).all()

    return jsonify(clean_json_data([{
        "portfolio_id"        : r.portfolio_id,
        "liquidity_ratio"     : safe_val(r.liquidity_ratio, 0.0),
        "counterparty_score"  : safe_val(r.counterparty_score, 0.0),
        "market_volatility"   : safe_val(r.market_volatility, 0.0),
        "concentration_risk"  : safe_val(r.concentration_risk, 0.0),
        "fx_exposure"         : safe_val(r.fx_exposure, 0.0),
        "credit_rating_score" : safe_val(r.credit_rating_score, 0.0),
        "transaction_velocity": safe_val(r.transaction_velocity, 0.0),
        "risk_label"          : r.risk_label,
        "risk_score"          : safe_val(r.risk_score, 0.0),
        "updated_at"          : r.updated_at,
    } for r in portfolios]))


# ════════════════════════════════════════════════════════════════════════════
# API — CASH FLOW
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/cash_flow')
@login_required
def get_cash_flow():
    days  = request.args.get('days', 30, type=int)
    rows  = CashFlow.query.order_by(CashFlow.date.desc()).limit(days).all()
    rows  = list(reversed(rows))   # chronological order

    return jsonify(clean_json_data([{
        "date"       : r.date,
        "actual"     : safe_val(r.actual, 0.0),
        "forecast"   : safe_val(r.forecast, 0.0),
        "lower_bound": safe_val(r.lower_bound, 0.0),
        "upper_bound": safe_val(r.upper_bound, 0.0),
        "mae_pct"    : safe_val(r.mae_pct, 0.0),
        "trend"      : r.trend,
    } for r in rows]))


# ════════════════════════════════════════════════════════════════════════════
# API — EXPENSES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/expenses')
@login_required
def get_expenses():
    category = request.args.get('category', None)
    dept     = request.args.get('department', None)
    limit    = request.args.get('limit', 50, type=int)

    query = Expense.query
    if category:
        query = query.filter_by(category=category)
    if dept:
        query = query.filter_by(department=dept)

    expenses = query.order_by(Expense.date.desc()).limit(limit).all()
    total    = db.session.query(db.func.sum(Expense.amount)).scalar() or 0

    return jsonify(clean_json_data({
        "total_amount": round(total, 2),
        "count"       : len(expenses),
        "data"        : [{
            "id"             : e.id,
            "date"           : e.date,
            "description"    : e.description,
            "department"     : e.department,
            "amount"         : safe_val(e.amount, 0.0),
            "category"       : e.category,
            "budget_variance": safe_val(e.budget_variance, 0.0),
            "approval_level" : e.approval_level,
            "is_recurring"   : e.is_recurring,
            "status"         : e.status,
        } for e in expenses],
    }))


# ════════════════════════════════════════════════════════════════════════════
# API — TERMINALS
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/terminals')
@login_required
def get_terminals():
    terminals = Terminal.query.order_by(Terminal.status).all()
    return jsonify(clean_json_data({
        "status": "success",
        "count" : len(terminals),
        "data"  : [{
            "terminal_id": t.terminal_id,
            "location"   : t.location,
            "status"     : t.status,
            "last_active": t.last_active,
            "ip_address" : t.ip_address,
        } for t in terminals],
    }))


# ════════════════════════════════════════════════════════════════════════════
# API — FILE UPLOAD + AI PIPELINE
# ════════════════════════════════════════════════════════════════════════════

@app.route('/run', methods=['POST'])
def run():
    print(">>> /run route called")

    # ── File validation ──
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only CSV and Excel files (.csv, .xlsx, .xls) are allowed"}), 400

    try:
        # ── Save file ──
        original_filename = file.filename or ""
        filename = secure_filename(original_filename)
        if not filename:
            return jsonify({"error": "Invalid filename"}), 400
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"File saved: {filepath}")

        # ── Read file with optimized processing ──
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.csv':
            # Read with low_memory=False for better performance on large files
            df = pd.read_csv(filepath, dtype=str, low_memory=False)

            # Handle combined CSV format (has source_table column)
            if 'source_table' in df.columns:
                print("Detected combined CSV format — stripping section headers")
                df = df[~df['source_table'].str.contains('===', na=False)]

            # Convert numeric columns more efficiently
            numeric_cols = []
            for col in df.columns:
                try:
                    # Try to convert to numeric, keep as string if fails
                    pd.to_numeric(df[col], errors='coerce')
                    numeric_cols.append(col)
                except (ValueError, TypeError):
                    continue

            # Convert only numeric columns
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        elif ext in ('.xls', '.xlsx'):
            df = pd.read_excel(filepath, engine='openpyxl' if ext == '.xlsx' else None)
        else:
            return jsonify({"error": "Unsupported file format"}), 400

        print(f"Dataframe loaded — rows: {len(df)}, cols: {len(df.columns)}")

        # ── Clean NaN / Inf more efficiently ──
        df = df.replace([np.inf, -np.inf], np.nan)
        raw_df = df.copy()
        # Fill NaN with 0 only for numeric columns to preserve string data
        numeric_df = df.select_dtypes(include=[np.number])
        df[numeric_df.columns] = numeric_df.fillna(0)

        # ── Run AI pipeline ──
        ai_results = []
        if AI_AVAILABLE:
            print("Running AI pipeline...")
            ai_results = run_all(verbose=True, filepath=filepath)
            print(f"AI pipeline complete — {len(ai_results)} module results")
        else:
            print("AI pipeline not available — skipping")

        # ── Build response with optimized data preview ──
        preview_size = min(100, len(df))  # Handle small files
        data_preview = df.head(preview_size).to_dict(orient='records')

        # Use the centralized clean_json_data function
        data_preview = clean_json_data(data_preview)
        ai_results = clean_json_data(ai_results) if ai_results else []
        data_quality = clean_json_data(build_data_quality_report(raw_df))
        thresholds = get_threshold_settings()
        alert_center = clean_json_data(build_alert_center(df, ai_results))
        scenario_simulator = clean_json_data(build_scenario_simulator(df, ai_results))
        explainable_ai = clean_json_data(build_explainable_ai_panel(df, ai_results))
        executive_summary = build_executive_summary(filename, df, ai_results, data_quality, alert_center, scenario_simulator)
        report_center = clean_json_data(build_report_center(ai_results, data_quality, alert_center, executive_summary))
        sync_uploaded_fraud_alerts(df, thresholds)
        history_item = persist_upload_history(filename, df, alert_center, ai_results, executive_summary, report_center)

        # Debug: Check data structures before JSON conversion
        print("DEBUG: About to create JSON response")
        print(f"DEBUG: ai_results type: {type(ai_results)}")
        print(f"DEBUG: scenario_simulator type: {type(scenario_simulator)}")
        
        response_data = {
            "status"    : "success",
            "filename"  : filename,
            "total_rows": len(df),
            "columns"   : df.columns.tolist(),
            "data"      : data_preview,
            "ai_results": ai_results,
            "data_quality": data_quality,
            "alert_center": alert_center,
            "scenario_simulator": scenario_simulator,
            "explainable_ai": explainable_ai,
            "executive_summary": executive_summary,
            "report_center": report_center,
            "upload_history_id": history_item.id,
            "thresholds": thresholds,
        }
        
        print("DEBUG: Created response data successfully")
        
        try:
            response = jsonify(response_data)
            print("DEBUG: JSON response created successfully")
            return response
        except Exception as json_error:
            print(f"DEBUG: JSON serialization error: {str(json_error)}")
            print(f"DEBUG: Error in response_data keys: {list(response_data.keys())}")
            return jsonify({"error": f"JSON serialization error: {str(json_error)}"}), 500

    except pd.errors.EmptyDataError:
        app.logger.warning("Empty file uploaded")
        return jsonify({"error": "The uploaded file is empty"}), 400
    except pd.errors.ParserError:
        app.logger.warning("Invalid file format")
        return jsonify({"error": "Invalid file format or corrupted data"}), 400
    except Exception as e:
        app.logger.error(f"Error in /run: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": f"Processing error: {str(e)}"}), 500


# ════════════════════════════════════════════════════════════════════════════
# API — ADMIN
# ════════════════════════════════════════════════════════════════════════════

@app.route('/api/users')
@login_required
@admin_required
def get_users():
    users = User.query.order_by(User.created_at.desc()).all()
    return jsonify([{
        "id"        : u.id,
        "username"  : u.username,
        "email"     : u.email,
        "full_name" : u.full_name,
        "role"      : u.role,
        "department": u.department,
        "is_active" : u.is_active,
        "last_login": u.last_login,
    } for u in users])


@app.route('/api/users/<int:user_id>/toggle', methods=['POST'])
@login_required
@admin_required
def toggle_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        return jsonify({"error": "Cannot deactivate your own account"}), 400
    user.is_active = 0 if user.is_active else 1
    db.session.commit()
    return jsonify({
        "status"   : "success",
        "is_active": user.is_active,
        "message"  : f"User {user.username} {'activated' if user.is_active else 'deactivated'}",
    })


# ════════════════════════════════════════════════════════════════════════════
# ERROR HANDLERS
# ════════════════════════════════════════════════════════════════════════════

@app.route('/favicon.ico')
def favicon():
    # Return a no-content response for browsers that request a favicon.
    return '', 204


def render_error_template(template_name, status_code, message):
    try:
        return render_template(template_name), status_code
    except TemplateNotFound:
        return jsonify({"error": message}), status_code


@app.errorhandler(403)
def forbidden(e):
    return render_error_template('403.html', 403, 'Forbidden')


@app.errorhandler(404)
def not_found(e):
    return render_error_template('404.html', 404, 'Not Found')


@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "File too large. Maximum size is 16 MB."}), 413


@app.errorhandler(500)
def server_error(e):
    return render_error_template('500.html', 500, 'Internal Server Error')


# ════════════════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════════════════

with app.app_context():
    db.create_all()
    ensure_threshold_settings()
    print("Database tables created / verified.")

if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    print("""
  ╔══════════════════════════════════════════════╗
  ║   TreasureAI — Treasury Management System   ║
  ║   Starting Flask development server...      ║
  ╚══════════════════════════════════════════════╝

  URL      : http://127.0.0.1:5000
  Admin    : titiksha.patil / Treasury@2026
  Analyst  : rahul.sharma   / Analyst@123
  """)
    app.run(debug=True, host='0.0.0.0', port=5000)
