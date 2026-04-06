import cv2
import time
from config import CAMERA_INDEX, BOX_COLOR, UNKNOWN_COLOR, TARGET_SIZE
from utils.helpers import extract_face, draw_bbox_and_name

class AttendanceService:
    def __init__(self, db_manager, detector, embedder, matcher):
        self.db = db_manager
        self.detector = detector
        self.embedder = embedder
        self.matcher = matcher

    def start_attendance(self, timeout=10):
        """Starts real-time video stream to mark present attendance for the active session."""
        active_session = self.db.get_active_session()
        if active_session is None:
            print("No active attendance session. Open a session first.")
            return False

        self.matcher.reload()

        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_INDEX)

        print(f"Starting attendance system... You have {timeout} seconds to scan your face.")
        print(f"Active session: {active_session['label']}")
        print("Mode: Marking 'Present' | The window will automatically close upon recording.")

        start_time = time.time()
        matched_student = False

        while True:
            # Check timeout
            if time.time() - start_time > timeout:
                print(f"Time limit of {timeout} seconds exceeded! Window closed.")
                print("No attendance recorded. Students without a Present record remain absent for this session.")
                break

            ret, frame = cap.read()
            if not ret:
                break
                
       
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            
            faces = self.detector.detect_faces(rgb_small_frame)
            
            for face in faces:
                
                box = [int(v * 2) for v in face['box']]
                
                
                rgb_full_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_crop = extract_face(rgb_full_frame, box, target_size=TARGET_SIZE)
                if face_crop is not None:
                    
                    embedding = self.embedder.get_embedding(face_crop)
                    
                    
                    name, student_id, confidence = self.matcher.match(embedding)
                    
                    if student_id:
                        color = BOX_COLOR
                        success, desc = self.db.mark_attendance(student_id, active_session["id"])
                        if success:
                            print(f"> PRESENT recorded for {name}. Thank you!")
                        else:
                            print(f"> {desc} ({name})")

                       
                        matched_student = True
                        break 
                    else:
                        color = UNKNOWN_COLOR
                        confidence = 0.0

                    
                    draw_bbox_and_name(frame, box, name, confidence, color)
            
            
            if matched_student:
                break
            
            
            time_left = int(timeout - (time.time() - start_time))
            cv2.putText(frame, f"Time left: {time_left}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            
            cv2.imshow('Attendance System', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        return matched_student

