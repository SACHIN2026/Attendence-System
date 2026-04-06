# Simple strings defining our schema
CREATE_STUDENTS_TABLE = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_number TEXT,
    name TEXT NOT NULL,
    email TEXT,
    phone TEXT
);
"""

CREATE_EMBEDDINGS_TABLE = """
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    FOREIGN KEY(student_id) REFERENCES students(id)
);
"""

CREATE_ATTENDANCE_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS attendance_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_code TEXT NOT NULL UNIQUE,
    session_date TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    is_active INTEGER NOT NULL DEFAULT 1
);
"""

CREATE_ATTENDANCE_TABLE = """
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT DEFAULT 'Present',
    session_id INTEGER,
    FOREIGN KEY(student_id) REFERENCES students(id),
    FOREIGN KEY(session_id) REFERENCES attendance_sessions(id)
);
"""

CREATE_SUMMARY_VIEW = """
CREATE VIEW IF NOT EXISTS student_attendance_summary AS
WITH legacy_counts AS (
    SELECT
        student_id,
        COUNT(CASE WHEN status = 'Present' AND session_id IS NULL THEN 1 END) AS legacy_present,
        COUNT(CASE WHEN status = 'Absent' AND session_id IS NULL THEN 1 END) AS legacy_absent
    FROM attendance
    GROUP BY student_id
),
session_presence AS (
    SELECT
        student_id,
        COUNT(DISTINCT session_id) AS session_present
    FROM attendance
    WHERE session_id IS NOT NULL AND status = 'Present'
    GROUP BY student_id
),
session_totals AS (
    SELECT COUNT(*) AS total_sessions
    FROM attendance_sessions
)
SELECT 
    s.id,
    s.roll_number,
    s.name,
    s.email,
    s.phone,
    COALESCE(l.legacy_present, 0) + COALESCE(p.session_present, 0) AS total_present,
    COALESCE(l.legacy_absent, 0) + COALESCE(t.total_sessions, 0) - COALESCE(p.session_present, 0) AS total_absent,
    ROUND(
        CAST(COALESCE(l.legacy_present, 0) + COALESCE(p.session_present, 0) AS FLOAT) /
        CASE
            WHEN COALESCE(l.legacy_present, 0) + COALESCE(l.legacy_absent, 0) + COALESCE(t.total_sessions, 0) = 0
                THEN 1
            ELSE COALESCE(l.legacy_present, 0) + COALESCE(l.legacy_absent, 0) + COALESCE(t.total_sessions, 0)
        END
        * 100,
        2
    ) AS attendance_percentage
FROM students s
LEFT JOIN legacy_counts l ON l.student_id = s.id
LEFT JOIN session_presence p ON p.student_id = s.id
CROSS JOIN session_totals t;
"""
