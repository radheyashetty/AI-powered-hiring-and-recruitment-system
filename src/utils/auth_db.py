"""SQLite storage for accounts, job postings and resume submissions.

Passwords are stored as salted PBKDF2 hashes. The database file lives at
data/app.db and holds uploaded resumes, so keep it out of version control.
"""
import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('student', 'hr')),
    salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    student_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    label TEXT NOT NULL,
    filename TEXT NOT NULL,
    pdf BLOB NOT NULL,
    github_url TEXT,
    candidate_json TEXT NOT NULL,
    fit_score REAL,
    semantic_score REAL,
    growth_score REAL,
    trajectory TEXT,
    decision TEXT,
    created_at TEXT NOT NULL
);
"""

_SUB_COLUMNS = (
    "s.id, s.job_id, s.student_id, s.source, s.label, s.filename, s.github_url, "
    "s.candidate_json, s.fit_score, s.semantic_score, s.growth_score, s.trajectory, "
    "s.decision, s.created_at, j.title AS job_title"
)


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with _conn() as con:
        con.executescript(SCHEMA)


# ---------------------------------------------------------------- users
def _hash(password, salt_hex):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 200_000
    ).hex()


def create_user(username, password, role, full_name):
    username = username.strip().lower()
    if role not in ("student", "hr"):
        return False, "Unknown role."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if not full_name.strip():
        return False, "Enter your full name."
    salt = secrets.token_hex(16)
    try:
        with _conn() as con:
            con.execute(
                "INSERT INTO users (username, full_name, role, salt, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (username, full_name.strip(), role, salt, _hash(password, salt), _now()),
            )
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    return True, "Account created."


def authenticate(username, password, role):
    username_clean = username.strip().lower()
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM users WHERE username = ?", (username_clean,)
        ).fetchone()
    if not row or row["role"] != role:
        return None
    if not hmac.compare_digest(row["password_hash"], _hash(password, row["salt"])):
        return None
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"]}


# ----------------------------------------------------------------- jobs
def create_job(title, description, user_id):
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO jobs (title, description, created_by, created_at) VALUES (?, ?, ?, ?)",
            (title.strip(), description.strip(), user_id, _now()),
        )
        return cur.lastrowid


def list_jobs(active_only=False):
    sql = (
        "SELECT j.*, (SELECT COUNT(*) FROM submissions s WHERE s.job_id = j.id) AS applicants "
        "FROM jobs j"
    )
    if active_only:
        sql += " WHERE j.active = 1"
    sql += " ORDER BY j.id DESC"
    with _conn() as con:
        return [dict(r) for r in con.execute(sql).fetchall()]


def set_job_active(job_id, active):
    with _conn() as con:
        con.execute("UPDATE jobs SET active = ? WHERE id = ?", (1 if active else 0, job_id))


def delete_job(job_id):
    with _conn() as con:
        con.execute("DELETE FROM jobs WHERE id = ?", (job_id,))


# ---------------------------------------------------------- submissions
def _sub_to_dict(row):
    data = dict(row)
    data["candidate"] = json.loads(data.pop("candidate_json"))
    return data


def save_submission(job_id, student_id, source, label, filename, pdf_bytes, github_url, result):
    """Store a scored resume. A student has one submission per job (re-submitting replaces it)."""
    with _conn() as con:
        if student_id is not None:
            con.execute(
                "DELETE FROM submissions WHERE job_id = ? AND student_id = ?", (job_id, student_id)
            )
        cur = con.execute(
            "INSERT INTO submissions (job_id, student_id, source, label, filename, pdf, github_url, "
            "candidate_json, fit_score, semantic_score, growth_score, trajectory, decision, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id, student_id, source, label, filename, pdf_bytes, github_url or None,
                json.dumps(result["candidate"], default=str),
                result["fit_score"], result["sem_score"], result["growth_score"],
                result["trajectory"], result["decision"], _now(),
            ),
        )
        return cur.lastrowid


def list_submissions(job_id=None, student_id=None):
    sql = f"SELECT {_SUB_COLUMNS} FROM submissions s JOIN jobs j ON j.id = s.job_id"
    clauses, params = [], []
    if job_id is not None:
        clauses.append("s.job_id = ?")
        params.append(job_id)
    if student_id is not None:
        clauses.append("s.student_id = ?")
        params.append(student_id)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY s.created_at DESC"
    with _conn() as con:
        return [_sub_to_dict(r) for r in con.execute(sql, params).fetchall()]


def get_resume_pdf(submission_id):
    with _conn() as con:
        row = con.execute("SELECT filename, pdf FROM submissions WHERE id = ?", (submission_id,)).fetchone()
    return (row["filename"], bytes(row["pdf"])) if row else (None, None)


def delete_submission(submission_id):
    with _conn() as con:
        con.execute("DELETE FROM submissions WHERE id = ?", (submission_id,))
