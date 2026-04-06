import os

# Project Roots & Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database", "attendance.db")

# Webcam settings
CAMERA_INDEX = 0

# Face Recognition settings
SIMILARITY_THRESHOLD = 0.60
TARGET_SIZE = (160, 160) # FaceNet target size

# UI Settings
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
UNKNOWN_COLOR = (0, 0, 255)
