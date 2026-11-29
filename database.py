import sqlite3
import datetime
import json
from typing import List, Dict, Any, Optional

DB_NAME = "bos_local_data.db"

def init_db():
    """Creates database tables if they do not exist yet."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    
    # 1. Optical flow displacement shift logs
    c.execute('''
        CREATE TABLE IF NOT EXISTS gas_shift_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            max_intensity REAL,
            avg_intensity REAL,
            status TEXT
        )
    ''')
    
    # 2. Gemini Multimodal AI incident diagnostic reports
    c.execute('''
        CREATE TABLE IF NOT EXISTS ai_incident_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            severity TEXT,
            hazard_classification TEXT,
            confidence_score REAL,
            plume_trajectory TEXT,
            risk_assessment TEXT,
            immediate_sop_actions TEXT,
            executive_summary TEXT,
            max_intensity REAL,
            raw_json TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def log_gas_shift(max_val: float, avg_val: float):
    """Logs the optical flow shift if notable disturbance is detected."""
    if max_val > 2.0:  
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status = "High Disturbance" if max_val > 5.0 else "Minor Shift"
        
        c.execute('''
            INSERT INTO gas_shift_logs (timestamp, max_intensity, avg_intensity, status)
            VALUES (?, ?, ?, ?)
        ''', (timestamp, float(max_val), float(avg_val), status))
        
        conn.commit()
        conn.close()
        print(f"[{timestamp}] DB Logged: {status} | Max: {max_val:.2f}")

def log_ai_incident(report: Dict[str, Any], max_intensity: float = 0.0) -> int:
    """Logs a structured Gemini incident report into the database."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    sop_actions_str = json.dumps(report.get("immediate_sop_actions", []))
    raw_json_str = json.dumps(report)
    
    c.execute('''
        INSERT INTO ai_incident_reports (
            timestamp, severity, hazard_classification, confidence_score,
            plume_trajectory, risk_assessment, immediate_sop_actions,
            executive_summary, max_intensity, raw_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        timestamp,
        report.get("severity", "UNKNOWN"),
        report.get("hazard_classification", "Unclassified"),
        float(report.get("confidence_score", 0.0)),
        report.get("plume_trajectory", "Unknown"),
        report.get("risk_assessment", ""),
        sop_actions_str,
        report.get("executive_summary", ""),
        float(max_intensity),
        raw_json_str
    ))
    
    report_id = c.lastrowid
    conn.commit()
    conn.close()
    print(f"[{timestamp}] AI Incident Report #{report_id} Logged: {report.get('severity')} - {report.get('hazard_classification')}")
    return report_id

def get_recent_gas_shifts(limit: int = 25) -> List[Dict[str, Any]]:
    """Retrieves recent gas shift detections."""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute('SELECT * FROM gas_shift_logs ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_recent_ai_incidents(limit: int = 10) -> List[Dict[str, Any]]:
    """Retrieves recent Gemini AI incident reports."""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute('SELECT * FROM ai_incident_reports ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    
    results = []
    for r in rows:
        d = dict(r)
        try:
            d["immediate_sop_actions"] = json.loads(d.get("immediate_sop_actions", "[]"))
        except Exception:
            pass
        results.append(d)
    return results
