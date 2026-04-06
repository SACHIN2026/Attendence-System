import cv2
import time
from config import CAMERA_INDEX, BOX_COLOR, TARGET_SIZE
from utils.helpers import extract_face

class EnrollmentService:
    def __init__(self, db_manager, detector, embedder):
        self.db = db_manager
        self.detector = detector
        self.embedder = embedder

    def enroll_student(self, name, roll_number=None, email=None, phone=None, required_samples=5):
        """Interactive camera session to enroll a new student."""
        print(f"Starting enrollment for {name}. Please look at the camera.")
        
        # Create student record with extra details
        student_id = self.db.add_student(name, roll_number, email, phone)
        
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_INDEX)
            
        samples_collected = 0
        last_capture_time = 0.0
        
        while samples_collected < required_samples:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break
                
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self.detector.detect_faces(rgb_frame)
            
            # Draw on frame for visual feedback
            display_frame = frame.copy()
            
            # We want to wait for a frame where ONLY ONE face is detected
            if len(faces) == 1:
                box = faces[0]['box']
                x, y, w, h = box
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), BOX_COLOR, 2)
                cv2.putText(display_frame, f"Capturing: {samples_collected}/{required_samples}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2)
                
                # Extract and embed
                face_crop = extract_face(rgb_frame, box, target_size=TARGET_SIZE)
                if face_crop is not None:
                    # Throttle embedding captures to once per second
                    current_time = time.time()
                    if current_time - last_capture_time > 1.0:
                        embedding = self.embedder.get_embedding(face_crop)
                        self.db.add_embedding(student_id, embedding)
                        samples_collected += 1
                        last_capture_time = current_time
            else:
                cv2.putText(display_frame, f"Ensure exactly 1 face. Found {len(faces)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow('Enrollment', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Enrollment cancelled.")
                break

        cap.release()
        cv2.destroyAllWindows()
        
        if samples_collected == required_samples:
            print(f"Successfully enrolled {name}!")
        else:
            print("Enrollment failed or incomplete.")
