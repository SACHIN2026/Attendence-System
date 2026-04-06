import csv
import os
import sqlite3
from datetime import datetime

import numpy as np

from config import DB_PATH
from database.models import (
    CREATE_ATTENDANCE_SESSIONS_TABLE,
    CREATE_ATTENDANCE_TABLE,
    CREATE_EMBEDDINGS_TABLE,
    CREATE_STUDENTS_TABLE,
    CREATE_SUMMARY_VIEW,
)


class DatabaseManager:
    def __init__(self, db_path=DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._initialize_db()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def _initialize_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(CREATE_STUDENTS_TABLE)

            try:
                cursor.execute("ALTER TABLE students ADD COLUMN roll_number TEXT")
            except sqlite3.OperationalError:
                pass

            try:
                cursor.execute("ALTER TABLE students ADD COLUMN email TEXT")
            except sqlite3.OperationalError:
                pass

            try:
                cursor.execute("ALTER TABLE students ADD COLUMN phone TEXT")
            except sqlite3.OperationalError:
                pass

            cursor.execute(CREATE_EMBEDDINGS_TABLE)
            cursor.execute(CREATE_ATTENDANCE_SESSIONS_TABLE)
            cursor.execute("DROP VIEW IF EXISTS student_attendance_summary")

            attendance_row = cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'attendance'"
            ).fetchone()

            if attendance_row is None:
                cursor.execute(CREATE_ATTENDANCE_TABLE)
            else:
                cursor.execute("PRAGMA table_info(attendance)")
                cols = [col[1] for col in cursor.fetchall()]
                normalized_sql = attendance_row[0].upper().replace(" ", "").replace("\n", "")
                needs_rebuild = (
                    "status" not in cols
                    or "session_id" not in cols
                    or "UNIQUE(STUDENT_ID,DATE)" in normalized_sql
                )

                if needs_rebuild:
                    cursor.execute("DROP TABLE IF EXISTS attendance_new")
                    cursor.execute(
                        """
                        CREATE TABLE attendance_new (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            student_id INTEGER NOT NULL,
                            date TEXT NOT NULL,
                            time TEXT NOT NULL,
                            status TEXT DEFAULT 'Present',
                            session_id INTEGER,
                            FOREIGN KEY(student_id) REFERENCES students(id),
                            FOREIGN KEY(session_id) REFERENCES attendance_sessions(id)
                        )
                        """
                    )

                    status_expr = "status" if "status" in cols else "'Present'"
                    session_expr = "session_id" if "session_id" in cols else "NULL"

                    cursor.execute(
                        f"""
                        INSERT INTO attendance_new (id, student_id, date, time, status, session_id)
                        SELECT id, student_id, date, time, {status_expr}, {session_expr}
                        FROM attendance
                        """
                    )

                    cursor.execute("DROP TABLE attendance")
                    cursor.execute("ALTER TABLE attendance_new RENAME TO attendance")
                else:
                    cursor.execute(
                        "UPDATE attendance SET status = 'Present' WHERE status IS NULL OR TRIM(status) = ''"
                    )

            cursor.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_student_session_unique
                ON attendance(student_id, session_id)
                WHERE session_id IS NOT NULL
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_session_id ON attendance(session_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_sessions_active ON attendance_sessions(is_active)"
            )
            cursor.execute(
                "UPDATE attendance_sessions SET is_active = 0 WHERE ended_at IS NOT NULL AND is_active != 0"
            )
            cursor.execute(CREATE_SUMMARY_VIEW)
            conn.commit()

    def _build_session_dict(self, row):
        if row is None:
            return None

        started_at = row[3]
        return {
            "id": row[0],
            "session_code": row[1],
            "session_date": row[2],
            "started_at": started_at,
            "ended_at": row[4],
            "is_active": bool(row[5]),
            "label": f"{row[1]} ({started_at})",
        }

    def add_student(self, name, roll_number=None, email=None, phone=None):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO students (name, roll_number, email, phone) VALUES (?, ?, ?, ?)",
                (name, roll_number, email, phone),
            )
            conn.commit()
            return cursor.lastrowid

    def get_all_student_summaries(self):
        results = []
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT roll_number, name, email, phone, total_present, total_absent, attendance_percentage
                FROM student_attendance_summary
                ORDER BY name ASC
                """
            )
            for row in cursor.fetchall():
                results.append(
                    {
                        "roll": row[0] or "N/A",
                        "name": row[1],
                        "email": row[2] or "N/A",
                        "phone": row[3] or "N/A",
                        "present": row[4],
                        "absent": row[5],
                        "percentage": row[6],
                    }
                )
        return results

    def add_embedding(self, student_id, embedding_array):
        embedding_bytes = embedding_array.astype(np.float32).tobytes()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO embeddings (student_id, embedding) VALUES (?, ?)",
                (student_id, embedding_bytes),
            )
            conn.commit()

    def get_all_embeddings(self):
        results = []
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT embeddings.student_id, students.name, embeddings.embedding
                FROM embeddings
                JOIN students ON embeddings.student_id = students.id
                """
            )
            rows = cursor.fetchall()

            for row in rows:
                embedding_array = np.frombuffer(row[2], dtype=np.float32)
                results.append(
                    {
                        "student_id": row[0],
                        "name": row[1],
                        "embedding": embedding_array,
                    }
                )
        return results

    def get_active_session(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            row = cursor.execute(
                """
                SELECT id, session_code, session_date, started_at, ended_at, is_active
                FROM attendance_sessions
                WHERE is_active = 1
                ORDER BY started_at DESC
                LIMIT 1
                """
            ).fetchone()
        return self._build_session_dict(row)

    def open_session(self):
        active_session = self.get_active_session()
        if active_session is not None:
            return False, active_session, "An attendance session is already active."

        now = datetime.now()
        session_code = now.strftime("SESSION-%Y%m%d-%H%M%S-%f")
        session_date = now.strftime("%Y-%m-%d")
        started_at = now.strftime("%Y-%m-%d %H:%M:%S")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO attendance_sessions (session_code, session_date, started_at, ended_at, is_active)
                VALUES (?, ?, ?, NULL, 1)
                """,
                (session_code, session_date, started_at),
            )
            conn.commit()

            row = cursor.execute(
                """
                SELECT id, session_code, session_date, started_at, ended_at, is_active
                FROM attendance_sessions
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()

        return True, self._build_session_dict(row), "Attendance session opened."

    def close_active_session(self):
        active_session = self.get_active_session()
        if active_session is None:
            return False, None, "No active attendance session to close."

        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE attendance_sessions
                SET ended_at = ?, is_active = 0
                WHERE id = ?
                """,
                (ended_at, active_session["id"]),
            )
            conn.commit()

            row = cursor.execute(
                """
                SELECT id, session_code, session_date, started_at, ended_at, is_active
                FROM attendance_sessions
                WHERE id = ?
                """,
                (active_session["id"],),
            ).fetchone()

        return True, self._build_session_dict(row), "Attendance session closed."

    def mark_attendance(self, student_id, session_id):
        now = datetime.now()
        current_date = now.strftime("%Y-%m-%d")
        current_time = now.strftime("%H:%M:%S")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            session_row = cursor.execute(
                """
                SELECT id
                FROM attendance_sessions
                WHERE id = ? AND is_active = 1
                """,
                (session_id,),
            ).fetchone()

            if session_row is None:
                return False, "Attendance session is not active."

            try:
                cursor.execute(
                    """
                    INSERT INTO attendance (student_id, date, time, status, session_id)
                    VALUES (?, ?, ?, 'Present', ?)
                    """,
                    (student_id, current_date, current_time, session_id),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                return False, "Attendance already recorded for this student in the active session."

        return True, "Marked Present"

    def _get_session_rosters(self, conn, dt_str=None):
        cursor = conn.cursor()
        params = ()
        date_filter = ""

        if dt_str is not None:
            date_filter = "WHERE session_date = ?"
            params = (dt_str,)

        session_rows = cursor.execute(
            f"""
            SELECT id, session_code, session_date, started_at, ended_at, is_active
            FROM attendance_sessions
            {date_filter}
            ORDER BY started_at DESC
            """,
            params,
        ).fetchall()

        rosters = []
        for row in session_rows:
            session = self._build_session_dict(row)
            records = cursor.execute(
                """
                SELECT
                    COALESCE(s.roll_number, 'N/A'),
                    s.name,
                    COALESCE(a.time, ''),
                    CASE WHEN a.id IS NOT NULL THEN 'Present' ELSE 'Absent' END
                FROM students s
                LEFT JOIN attendance a
                    ON a.student_id = s.id
                    AND a.session_id = ?
                    AND a.status = 'Present'
                ORDER BY s.name ASC
                """,
                (session["id"],),
            ).fetchall()

            rosters.append(
                {
                    "session": session,
                    "records": [
                        {
                            "roll": record[0],
                            "name": record[1],
                            "time": record[2] or "N/A",
                            "status": record[3],
                        }
                        for record in records
                    ],
                }
            )

        return rosters

    def export_attendance(self, log_path="attendance_log.csv", summary_path="attendance_summary.csv"):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            log_rows = []

            legacy_rows = cursor.execute(
                """
                SELECT
                    COALESCE(s.roll_number, 'N/A'),
                    s.name,
                    'LEGACY',
                    a.date,
                    a.time,
                    a.status
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE a.session_id IS NULL
                ORDER BY a.date DESC, a.time DESC, s.name ASC
                """
            ).fetchall()
            log_rows.extend(legacy_rows)

            for roster in self._get_session_rosters(conn):
                session = roster["session"]
                for record in roster["records"]:
                    log_rows.append(
                        (
                            record["roll"],
                            record["name"],
                            session["session_code"],
                            session["session_date"],
                            record["time"],
                            record["status"],
                        )
                    )

            with open(log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Roll No.", "Student Name", "Session", "Date", "Time", "Status"])
                writer.writerows(log_rows)

            summary_rows = cursor.execute(
                """
                SELECT
                    COALESCE(roll_number, 'N/A'),
                    name,
                    total_present,
                    total_absent,
                    attendance_percentage
                FROM student_attendance_summary
                ORDER BY name ASC
                """
            ).fetchall()

            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Roll No.", "Student Name", "Total Present", "Total Absent", "Percentage (%)"])
                writer.writerows(summary_rows)

            return len(log_rows), len(summary_rows)

    def get_daily_attendance(self, dt_str=None):
        if dt_str is None:
            dt_str = datetime.now().strftime("%Y-%m-%d")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            legacy_rows = cursor.execute(
                """
                SELECT
                    COALESCE(s.roll_number, 'N/A'),
                    s.name,
                    a.time,
                    a.status
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE a.date = ? AND a.session_id IS NULL
                ORDER BY a.time DESC, s.name ASC
                """,
                (dt_str,),
            ).fetchall()

            return {
                "date": dt_str,
                "legacy_records": [
                    {
                        "roll": row[0],
                        "name": row[1],
                        "time": row[2],
                        "status": row[3],
                    }
                    for row in legacy_rows
                ],
                "sessions": self._get_session_rosters(conn, dt_str=dt_str),
            }
