# Automated Attendance System

A full python-based real-time face recognition attendance system using webcam.

## Attendance Flow
- Open an attendance session from the CLI before scanning faces.
- Mark attendance records only `Present` entries for the active session.
- `Absent` is inferred in reports for students who do not receive a `Present` record in a session.
- Multiple sessions can exist on the same date.

## Stack
- Face Detection: `MTCNN`
- Face Embedding: `FaceNet` (`keras-facenet` wrapper)
- Evaluation: Cosine Similarity
- Backend DB: `SQLite3`

## Directory Structure
- `project/main.py`: Interactive CLI entry point.
- `project/config.py`: Global parameters and file paths.
- `project/database/`: SQLite backend script & DB initialization logic.
- `project/face_recognition/`: Wrappers for MTCNN, FaceNet and the Matching Logic.
- `project/services/`: Specific services for taking attendance and capturing multi-face enrollment.
- `project/utils/`: BBox rendering and cosine similarity handlers.

## Getting Started

1. Set up a virtual env:
   ```bash
   python -m venv venv
   source venv/bin/activate  
   ```
2. Install requirements
   ```bash
   pip install -r requirements.txt
   ```
3. Run
   ```bash
   python main.py
   ```

* Note: Avoid multiple people appearing in the `Enroll Student` workflow to guarantee correct embeddings.
