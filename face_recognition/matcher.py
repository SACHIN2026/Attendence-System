from utils.helpers import calculate_cosine_similarity
from config import SIMILARITY_THRESHOLD

class FaceMatcher:
    def __init__(self, db_manager):
        """Initializes matcher with a database instance to query existing embeddings."""
        self.db_manager = db_manager
        self.known_embeddings = []
        self._load_known_faces()

    def _load_known_faces(self):
        """Loads all embeddings into memory for fast comparison."""
        self.known_embeddings = self.db_manager.get_all_embeddings()

    def reload(self):
        """Reloads embeddings from DB. Should be called after new enrollments."""
        self._load_known_faces()

    def match(self, current_embedding):
        """
        Find the best matching face in the database.
        Returns (student_name, student_id, max_similarity) or ("UNKNOWN", None, None).
        """
        if not self.known_embeddings:
             return "UNKNOWN", None, 0.0

        best_match_name = "UNKNOWN"
        best_match_id = None
        max_similarity = -1.0

        for record in self.known_embeddings:
            sim = calculate_cosine_similarity(current_embedding, record['embedding'])
            if sim > max_similarity:
                max_similarity = sim
                if sim >= SIMILARITY_THRESHOLD:
                    best_match_name = record['name']
                    best_match_id = record['student_id']

        return best_match_name, best_match_id, max_similarity
