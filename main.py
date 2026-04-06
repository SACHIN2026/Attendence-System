import os
import sys

from database.db import DatabaseManager


def print_active_session(db_manager):
    active_session = db_manager.get_active_session()
    if active_session is None:
        print("Active Session: None")
    else:
        print(f"Active Session: {active_session['label']}")


def print_daily_records(db_manager):
    records = db_manager.get_daily_attendance()
    print(f"\n--- Today's Record ({records['date']}) ---")

    if not records["sessions"] and not records["legacy_records"]:
        print("No records yet today.")
        print("--------------------------")
        return

    for roster in records["sessions"]:
        session = roster["session"]
        status_label = "OPEN" if session["is_active"] else "CLOSED"
        print(f"\nSession: {session['label']} [{status_label}]")
        if not roster["records"]:
            print("No students enrolled.")
        else:
            for record in roster["records"]:
                print(
                    f"[{record['time']}] {record['roll']} - {record['name']} - ({record['status'].upper()})"
                )

    if records["legacy_records"]:
        print("\nLegacy Records:")
        for record in records["legacy_records"]:
            print(f"[{record['time']}] {record['roll']} - {record['name']} - ({record['status'].upper()})")

    print("--------------------------")


def load_face_services(db_manager):
    try:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        import tensorflow as tf
        from face_recognition.detector import FaceDetector
        from face_recognition.embedder import FaceEmbedder
        from face_recognition.matcher import FaceMatcher
        from services.attendance import AttendanceService
        from services.enrollment import EnrollmentService

        tf.get_logger().setLevel("ERROR")
        tf.keras.utils.disable_interactive_logging()

        detector = FaceDetector()
        embedder = FaceEmbedder()
        matcher = FaceMatcher(db_manager)
        return (
            EnrollmentService(db_manager, detector, embedder),
            AttendanceService(db_manager, detector, embedder, matcher),
            None,
        )
    except Exception as exc:
        return None, None, exc


def main():
    print("Initializing Automated Attendance System...")
    print("Camera models will load only when needed.")

    db_manager = DatabaseManager()
    enrollment_svc = None
    attendance_svc = None

    while True:
        print("\n=== Automated Attendance System ===")
        print_active_session(db_manager)
        print("1. Enroll Student")
        print("2. Open Attendance Session")
        print("3. Mark Attendance (Camera -> Log Present)")
        print("4. Close Active Session")
        print("5. Export Report (CSV)")
        print("6. View Today's Record")
        print("7. View Full Attendance Summary")
        print("8. Exit")

        choice = input("Enter choice (1-8): ")

        if choice == "1":
            if enrollment_svc is None:
                print("Loading face-recognition models...")
                enrollment_svc, attendance_svc, error = load_face_services(db_manager)
                if error is not None:
                    print(f"Failed to load face-recognition models: {error}")
                    continue

            name = input("Enter student's full name: ").strip()
            if name:
                roll_number = input("Enter roll number (optional): ").strip() or None
                email = input("Enter email address (optional): ").strip() or None
                phone = input("Enter phone number (optional): ").strip() or None
                enrollment_svc.enroll_student(name, roll_number, email, phone)
            else:
                print("Name cannot be empty.")

        elif choice == "2":
            success, session, message = db_manager.open_session()
            print(message)
            if session is not None:
                print(f"Session: {session['label']}")

        elif choice == "3":
            if attendance_svc is None:
                print("Loading face-recognition models...")
                enrollment_svc, attendance_svc, error = load_face_services(db_manager)
                if error is not None:
                    print(f"Failed to load face-recognition models: {error}")
                    continue

            attendance_svc.start_attendance(timeout=10)

        elif choice == "4":
            success, session, message = db_manager.close_active_session()
            print(message)
            if success and session is not None:
                print(f"Closed: {session['label']}")

        elif choice == "5":
            base_name = input("Enter output CSV prefix [default: attendance]: ").strip()
            if not base_name:
                base_name = "attendance"
            log_path = f"{base_name}_log.csv"
            summary_path = f"{base_name}_summary.csv"

            log_count, summary_count = db_manager.export_attendance(log_path, summary_path)
            print("\n--- Export Successful ---")
            print(f"[{log_count} Records] Saved full activity log to -> {log_path}")
            print(f"[{summary_count} Records] Saved aggregated summary to -> {summary_path}")
            print("-------------------------")

        elif choice == "6":
            print_daily_records(db_manager)

        elif choice == "7":
            summary = db_manager.get_all_student_summaries()
            print("\n--- Full Attendance Summary ---")
            if not summary:
                print("No data available.")
            else:
                print(f"{'Roll No.':<12} | {'Name':<20} | {'Present':<7} | {'Absent':<6} | {'%':<6} | {'Email'}")
                print("-" * 80)
                for item in summary:
                    print(
                        f"{item['roll']:<12} | {item['name']:<20} | {item['present']:<7} | "
                        f"{item['absent']:<6} | {item['percentage']:<6} | {item['email']}"
                    )
            print("------------------------------")

        elif choice == "8":
            print("Exiting. Goodbye!")
            sys.exit(0)

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
