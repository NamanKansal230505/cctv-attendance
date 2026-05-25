from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
ENROLL_DIR = DATA_DIR / "enrollments"
FRONTEND_DIR = BASE_DIR / "frontend"
DB_PATH = DATA_DIR / "attendance.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
ENROLL_DIR.mkdir(parents=True, exist_ok=True)

# Face engine
FACE_MODEL_PACK = "buffalo_l"  # SCRFD-10G detector + ArcFace ResNet50 (SOTA)
DETECTOR_INPUT_SIZE = (640, 640)  # increase to (1280, 1280) for very-far CCTV faces
DETECTION_THRESHOLD = 0.5
RECOGNITION_THRESHOLD = 0.42  # cosine similarity, tuned for ArcFace embeddings
EMBEDDING_DIM = 512

# Attendance
ATTENDANCE_COOLDOWN_SECONDS = 60 * 5  # don't log same person twice within 5 min
