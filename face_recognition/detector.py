from mtcnn import MTCNN

class FaceDetector:
    def __init__(self):
        """Initializes the MTCNN face detector."""
        self.detector = MTCNN()

    def detect_faces(self, image_rgb):
        """
        Detect faces in an RGB image.
        Returns a list of dictionaries containing 'box', 'confidence', and 'keypoints'.
        """
        results = self.detector.detect_faces(image_rgb)
        faces = []
        for result in results:
            if result['confidence'] > 0.90:
                faces.append({
                    'box': result['box'],
                    'confidence': result['confidence']
                })
        return faces
