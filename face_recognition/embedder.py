from keras_facenet import FaceNet
import numpy as np
from config import TARGET_SIZE

class FaceEmbedder:
    def __init__(self):
        """Initializes the FaceNet model."""
        self.embedder = FaceNet()

    def get_embedding(self, face_image):
        """
        Get the 512-D embedding for a given face cutout.
        Assumes it is already an RGB image and appropriately cropped/resized.
        """
       
        face_pixels = np.expand_dims(face_image, axis=0)
        
        
        embeddings = self.embedder.embeddings(face_pixels)
        
        
        return embeddings[0]
