""" 
TreasureAI — Dummy Data Seed Script 
Run once: python seed.py 
Populates SQLite with realistic BFSI test data 
""" 

import sqlite3 
from werkzeug.security import generate_password_hash
from datetime import datetime, timedelta 
import random 
import os

# Use instance folder to match Flask-SQLAlchemy default for 'sqlite:///db.sqlite'
DB_DIR = "instance"
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)
DB = os.path.join(DB_DIR, "db.sqlite") 
random.seed(42) 

def hash_pw(password): 
    # Using the same hashing method as app.py
    return generate_password_hash(password, method='pbkdf2:sha256')

def run(): 
    conn = sqlite3.connect(DB) 
    c = conn.cursor() 

    # ── CREATE TABLES ────────────────────────────────────────── 
    c.executescript(""" 
    DROP TABLE IF EXISTS user;
    DROP TABLE IF EXISTS transactions;
    DROP TABLE IF EXISTS fraud_alerts;
    DROP TABLE IF EXISTS cash_flow;
    DROP TABLE IF EXISTS risk_portfolio;
    DROP TABLE IF EXISTS expenses;
    DROP TABLE IF EXISTS terminals;

    CREATE TABLE IF NOT EXISTS user ( 
        id          INTEGER PRIMARY KEY AUTOINCREMENT, 
        username    TEXT UNIQUE NOT NULL, 
        email       TEXT UNIQUE NOT NULL, 
        password    TEXT NOT NULL, 
        role        TEXT NOT NULL DEFAULT 'analyst', 
        full_name   TEXT, 
        department  TEXT, 
        created_at  TEXT, 
        last_login  TEXT, 
        is_active   INTEGER DEFAULT 1 
    ); 

    CREATE TABLE IF NOT EXISTS transactions ( 
        id                INTEGER PRIMARY KEY AUTOINCREMENT, 
        txn_id            TEXT UNIQUE NOT NULL, 
        amount            REAL NOT NULL, 
        txn_type          TEXT, 
        department        TEXT, 
        counterparty      TEXT, 
        hour              INTEGER, 
        day_of_week       INTEGER, 
        location_risk     REAL, 
        velocity_score    REAL, 
        counterparty_risk REAL, 
        anomaly_score     REAL, 
        is_fraud          INTEGER DEFAULT 0, 
        status            TEXT DEFAULT 'NORMAL', 
        category          TEXT, 
        description       TEXT, 
        created_at        TEXT 
    ); 

    CREATE TABLE IF NOT EXISTS fraud_alerts ( 
        id            INTEGER PRIMARY KEY AUTOINCREMENT, 
        txn_id        TEXT NOT NULL, 
        alert_type    TEXT, 
        severity      TEXT, 
        anomaly_score REAL, 
        amount        REAL, 
        description   TEXT, 
        status        TEXT DEFAULT 'OPEN', 
        resolved_by   TEXT, 
        created_at    TEXT, 
        resolved_at   TEXT 
    ); 

    CREATE TABLE IF NOT EXISTS cash_flow ( 
        id          INTEGER PRIMARY KEY AUTOINCREMENT, 
        date        TEXT NOT NULL, 
        actual      REAL, 
        forecast    REAL, 
        lower_bound REAL, 
        upper_bound REAL, 
        mae_pct     REAL, 
        trend       TEXT 
    ); 

    CREATE TABLE IF NOT EXISTS risk_portfolio ( 
        id                  INTEGER PRIMARY KEY AUTOINCREMENT, 
        portfolio_id        TEXT UNIQUE NOT NULL, 
        liquidity_ratio     REAL, 
        counterparty_score  REAL, 
        market_volatility   REAL, 
        concentration_risk  REAL, 
        fx_exposure         REAL, 
        credit_rating_score REAL, 
        transaction_velocity REAL, 
        risk_label          TEXT, 
        risk_score          REAL, 
        updated_at          TEXT 
    ); 

    CREATE TABLE IF NOT EXISTS expenses ( 
        id              INTEGER PRIMARY KEY AUTOINCREMENT, 
        date            TEXT, 
        description     TEXT, 
        department      TEXT, 
        amount          REAL, 
        category        TEXT, 
        budget_variance REAL, 
        approval_level  INTEGER, 
        is_recurring    INTEGER, 
        status          TEXT DEFAULT 'APPROVED', 
        created_at      TEXT 
    ); 

    CREATE TABLE IF NOT EXISTS terminals ( 
        id              INTEGER PRIMARY KEY AUTOINCREMENT, 
        terminal_id     TEXT UNIQUE NOT NULL, 
        location        TEXT, 
        status          TEXT, 
        last_active     TEXT, 
        ip_address      TEXT 
    );
    """) 

    # ── USERS ────────────────────────────────────────────────── 
    users = [ 
        ("titiksha.patil",  "titiksha@ghrce.edu.in",   hash_pw("Treasury@2026"), "admin",   "Titiksha Sharad Patil", "Treasury"), 
        ("sachin.zurange",  "sachin.zurange@gmail.com", hash_pw("Mentor@2026"),   "admin",   "Prof. Sachin Y. Zurange", "Research"), 
        ("rahul.sharma",    "rahul.sharma@bfsi.in",     hash_pw("Analyst@123"),   "analyst", "Rahul Sharma",           "Risk"), 
        ("priya.desai",     "priya.desai@bfsi.in",      hash_pw("Analyst@123"),   "analyst", "Priya Desai",            "Finance"), 
        ("amit.kulkarni",   "amit.kulkarni@bfsi.in",    hash_pw("Viewer@123"),    "viewer",  "Amit Kulkarni",          "Compliance"), 
        ("neha.joshi",      "neha.joshi@bfsi.in",       hash_pw("Viewer@123"),    "viewer",  "Neha Joshi",             "IT"), 
    ] 
    c.executemany(""" 
        INSERT OR IGNORE INTO user 
        (username,email,password,role,full_name,department,created_at,last_login) 
        VALUES (?,?,?,?,?,?,?,?) 
    """, [(u[0],u[1],u[2],u[3],u[4],u[5], 
           "2026-01-01 09:00:00","2026-03-18 08:30:00") for u in users]) 
    print(f"  Users        : {len(users)} inserted") 

    # ── TERMINALS ──────────────────────────────────────────────
    terminal_ids = ["1003", "1004", "1005", "1006", "1007", "1008"]
    locations = ["Mumbai Main Branch", "Delhi Regional Hub", "Bangalore Tech Center", "Chennai Operations", "Pune Support Office", "Kolkata Sales Point"]
    terminal_rows = []
    for i, tid in enumerate(terminal_ids):
        status = random.choice(["ONLINE", "ONLINE", "ONLINE", "OFFLINE", "MAINTENANCE"])
        last_act = (datetime.now() - timedelta(minutes=random.randint(0, 1440))).strftime("%Y-%m-%d %H:%M:%S")
        ip = f"192.168.1.{100 + i}"
        terminal_rows.append((tid, locations[i], status, last_act, ip))
    
    c.executemany("""
        INSERT OR IGNORE INTO terminals
        (terminal_id, location, status, last_active, ip_address)
        VALUES (?,?,?,?,?)
    """, terminal_rows)
    print(f"  Terminals    : {len(terminal_rows)} inserted (IDs 1003-1008)")

    # ── CASH FLOW (365 days) ─────────────────────────────────── 
    cf_rows = [] 
    base = 820000 
    start = datetime(2025, 4, 1) 
    for i in range(365): 
        date = start + timedelta(days=i) 
        trend_val = base + i * 800 
        weekly    = 50000 * (1 if date.weekday() < 5 else -0.4) 
        monthly   = 30000 * (1 if date.day < 15 else -0.2) 
        noise     = random.randint(-20000, 20000) 
        actual    = round(trend_val + weekly + monthly + noise, 2) 
        forecast  = round(actual + random.randint(-15000, 15000), 2) 
        lo        = round(forecast - random.randint(8000, 18000), 2) 
        hi        = round(forecast + random.randint(8000, 18000), 2) 
        mae       = round(random.uniform(3.5, 5.8), 2) 
        trend_lbl = "UP" if i == 0 or actual > cf_rows[-1][2] else "DOWN" 
        cf_rows.append((date.strftime("%Y-%m-%d"), actual, forecast, lo, hi, mae, trend_lbl)) 
    c.executemany(""" 
        INSERT OR IGNORE INTO cash_flow 
        (date,actual,forecast,lower_bound,upper_bound,mae_pct,trend) 
        VALUES (?,?,?,?,?,?,?) 
    """, cf_rows) 
    print(f"  Cash Flow    : {len(cf_rows)} days") 

    # ── TRANSACTIONS (500 normal + 30 fraud) ─────────────────── 
    departments  = ["Treasury","Risk","Finance","Compliance","IT"] 
    counterparties = ["HDFC Bank","ICICI Bank","SBI","Axis Bank","Kotak Bank", 
                      "RBI Settlement","NSE Clearing","BSE Clearing", 
                      "Vendor A","Vendor B","Client Corp X","Client Corp Y"] 
    categories   = ["Travel","IT Infrastructure","Personnel","Compliance","Operations"] 
    descriptions = [ 
        "International wire transfer","Salary disbursement","Cloud infrastructure billing", 
        "Compliance audit fee","Travel reimbursement","Vendor payment","Insurance premium", 
        "Regulatory filing fee","IT license renewal","Staff training expense", 
        "Office supplies","Marketing expense","Legal retainer","Courier charges", 
    ] 
    txn_rows = [] 
    ts_base = datetime(2025, 10, 1) 

    # Normal transactions 
    for i in range(500): 
        dt = ts_base + timedelta(hours=random.randint(0, 4320)) 
        txn_rows.append(( 
            f"TXN-{100000+i}", 
            round(random.lognormvariate(8, 1.2), 2), 
            random.choice(["DEBIT","CREDIT"]) or "DEBIT", 
            random.choice(departments), 
            random.choice(counterparties), 
            random.randint(8, 20), 
            dt.weekday(), 
            round(random.uniform(0.02, 0.30), 3), 
            round(random.uniform(0.01, 0.40), 3), 
            round(random.uniform(0.02, 0.35), 3), 
            round(random.uniform(0.01, 0.45), 3), 
            0, "NORMAL", 
            random.choice(categories), 
            random.choice(descriptions), 
            dt.strftime("%Y-%m-%d %H:%M:%S") 
        )) 

    # Fraud transactions 
    fraud_descs = [ 
        "Unusual high-value midnight transfer", 
        "Geographic anomaly — foreign IP detected", 
        "Velocity breach — 18 transactions in 1 hour", 
        "Duplicate payment detected", 
        "Unrecognized counterparty", 
        "Amount exceeds daily limit", 
    ] 
    for i in range(30): 
        dt = ts_base + timedelta(hours=random.randint(0, 4320)) 
        score = round(random.uniform(0.76, 0.98), 3) 
        txn_rows.append(( 
            f"TXN-F{200000+i}", 
            round(random.lognormvariate(11, 1.5), 2), 
            "DEBIT", 
            random.choice(departments), 
            random.choice(counterparties), 
            random.choice([0, 1, 2, 3, 22, 23]), 
            dt.weekday(), 
            round(random.uniform(0.72, 0.98), 3), 
            round(random.uniform(0.78, 0.99), 3), 
            round(random.uniform(0.70, 0.97), 3), 
            score, 
            1, "FLAGGED", 
            "Operations", 
            random.choice(fraud_descs), 
            dt.strftime("%Y-%m-%d %H:%M:%S") 
        )) 

    random.shuffle(txn_rows) 
    c.executemany(""" 
        INSERT OR IGNORE INTO transactions 
        (txn_id,amount,txn_type,department,counterparty,hour,day_of_week, 
         location_risk,velocity_score,counterparty_risk,anomaly_score, 
         is_fraud,status,category,description,created_at) 
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) 
    """, txn_rows) 
    print(f"  Transactions : {len(txn_rows)} (500 normal + 30 fraud)") 

    # ── FRAUD ALERTS ─────────────────────────────────────────── 
    alert_types = [ 
        ("High Velocity Transaction",  "HIGH",   "18 transactions in under 60 minutes — velocity threshold breached"), 
        ("Geographic Anomaly",         "HIGH",   "Transaction originated from high-risk geographic zone"), 
        ("Late Night Large Transfer",  "MEDIUM", "High-value debit at 02:14 outside normal operating hours"), 
        ("Duplicate Payment",          "MEDIUM", "Same amount to same counterparty within 30 minutes"), 
        ("Unrecognised Counterparty",  "LOW",    "Counterparty not in approved vendor list"), 
        ("Daily Limit Breach",         "HIGH",   "Transaction exceeds configured daily transaction limit"), 
    ] 
    alert_rows = [] 
    fraud_txns = [r[0] for r in txn_rows if r[12] == "FLAGGED"][:20] 
    statuses   = ["OPEN", "OPEN", "OPEN", "REVIEW", "RESOLVED"] 
    for i, txn in enumerate(fraud_txns): 
        atype, sev, desc = random.choice(alert_types) 
        status = random.choice(statuses) 
        amt    = round(random.lognormvariate(11, 1.2), 2) 
        dt     = ts_base + timedelta(hours=random.randint(0, 4320)) 
        alert_rows.append(( 
            txn, atype, sev, 
            round(random.uniform(0.76, 0.99), 3), 
            amt, desc, status, 
            "rahul.sharma" if status == "RESOLVED" else None, 
            dt.strftime("%Y-%m-%d %H:%M:%S"), 
            (dt + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S") if status == "RESOLVED" else None 
        )) 
    c.executemany(""" 
        INSERT INTO fraud_alerts 
        (txn_id,alert_type,severity,anomaly_score,amount,description, 
         status,resolved_by,created_at,resolved_at) 
        VALUES (?,?,?,?,?,?,?,?,?,?) 
    """, alert_rows) 
    print(f"  Fraud Alerts : {len(alert_rows)}") 

    # ── RISK PORTFOLIO (50 positions) ────────────────────────── 
    risk_rows = [] 
    for i in range(50): 
        liq  = round(random.uniform(0.10, 0.95), 3) 
        cpty = round(random.uniform(0.20, 0.95), 3) 
        vol  = round(random.uniform(0.05, 0.80), 3) 
        conc = round(random.uniform(0.05, 0.75), 3) 
        fx   = round(random.uniform(0.05, 0.90), 3) 
        cred = round(random.uniform(0.30, 1.00), 3) 
        vel  = round(random.uniform(0.05, 0.70), 3) 
        score = round( 
            0.25*(1-liq) + 0.20*(1-cpty) + 0.20*vol + 
            0.15*conc + 0.10*fx + 0.10*(1-cred), 3 
        ) 
        label = "HIGH" if score > 0.55 else "MEDIUM" if score > 0.30 else "LOW" 
        risk_rows.append(( 
            f"PTF-{str(i+1).zfill(3)}", 
            liq, cpty, vol, conc, fx, cred, vel, 
            label, score, 
            "2026-03-18 08:00:00" 
        )) 
    c.executemany(""" 
        INSERT OR IGNORE INTO risk_portfolio 
        (portfolio_id,liquidity_ratio,counterparty_score,market_volatility, 
         concentration_risk,fx_exposure,credit_rating_score,transaction_velocity, 
         risk_label,risk_score,updated_at) 
        VALUES (?,?,?,?,?,?,?,?,?,?,?) 
    """, risk_rows) 
    print(f"  Risk Portfolio: {len(risk_rows)} positions") 

    # ── EXPENSES (200 records) ───────────────────────────────── 
    exp_descriptions = { 
        "Travel":           ["International conference registration","Client visit — Mumbai", 
                             "Team offsite — Pune","Flight booking — Delhi summit"], 
        "IT Infrastructure":["AWS Cloud Q1 billing","Data center maintenance", 
                             "Security software license","ERP upgrade project"], 
        "Personnel":        ["Salaries — March 2026","Staff training — Risk module", 
                             "Performance bonus Q4","Recruitment agency fee"], 
        "Compliance":       ["Basel IV compliance audit","IFRS 9 advisory fee", 
                             "RBI inspection preparation","Legal retainer — quarterly"], 
        "Operations":       ["Office supplies","Courier and logistics", 
                             "Facility maintenance","Stationery and printing"], 
    } 
    exp_rows = [] 
    exp_start = datetime(2025, 10, 1) 
    for i in range(200): 
        cat  = random.choice(categories) 
        dept = random.choice(departments) 
        desc = random.choice(exp_descriptions[cat]) 
        amt  = round(random.lognormvariate(7.5, 1.3), 2) 
        var  = round(random.uniform(-8, 10), 2) 
        dt   = exp_start + timedelta(days=random.randint(0, 168)) 
        stat = random.choices( 
            ["APPROVED","APPROVED","APPROVED","REVIEW","PROCESSED"], 
            weights=[60, 60, 60, 10, 10] 
        )[0] 
        exp_rows.append(( 
            dt.strftime("%Y-%m-%d"), desc, dept, amt, cat, var, 
            random.randint(1, 4), random.randint(0, 1), stat, 
            dt.strftime("%Y-%m-%d %H:%M:%S") 
        )) 
    c.executemany(""" 
        INSERT INTO expenses 
        (date,description,department,amount,category,budget_variance, 
         approval_level,is_recurring,status,created_at) 
        VALUES (?,?,?,?,?,?,?,?,?,?) 
    """, exp_rows) 
    print(f"  Expenses     : {len(exp_rows)} records") 

    conn.commit() 
    conn.close() 

    print() 
    print("=" * 45) 
    print(f"  Database seeded: {DB}") 
    print("=" * 45) 
    print() 
    print("  TEST CREDENTIALS") 
    print("  ─────────────────────────────────────") 
    print("  Admin   : titiksha.patil / Treasury@2026") 
    print("  Admin   : sachin.zurange / Mentor@2026") 
    print("  Analyst : rahul.sharma   / Analyst@123") 
    print("  Analyst : priya.desai    / Analyst@123") 
    print("  Viewer  : amit.kulkarni  / Viewer@123") 
    print("  Viewer  : neha.joshi     / Viewer@123") 
    print("  ─────────────────────────────────────") 
    print() 
    print("  Run your app: python app.py") 

if __name__ == "__main__": 
    run() 
