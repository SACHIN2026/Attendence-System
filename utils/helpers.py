import cv2
import numpy as np

def calculate_cosine_similarity(embedding1, embedding2):
    """Calculate the cosine similarity between two embeddings."""
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def extract_face(frame, box, target_size=(160, 160)):
    """Extract a face from a bounding box and resize for FaceNet."""
    x, y, width, height = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
        
    face = cv2.resize(face, target_size)
    return face

def draw_bbox_and_name(frame, box, name, confidence, color):
    """Draw a bounding box and display the name and confidence."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    text = f"{name} ({confidence:.2f})" if name != "UNKNOWN" else "UNKNOWN"
    cv2.putText(frame, text, (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
