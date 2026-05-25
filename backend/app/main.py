from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import DATA_DIR, FRONTEND_DIR
from .database import init_db
from .face_engine import FaceEngine
from .routes import attendance, enrollment, recognition, users


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Warm-load InsightFace so first request isn't slow.
    # First run downloads ~300 MB of model weights — this may take a minute.
    print("[face-engine] loading buffalo_l (first run downloads ~300MB)...")
    FaceEngine.instance()
    print("[face-engine] ready.")
    yield


app = FastAPI(title="CCTV Attendance", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(enrollment.router)
app.include_router(recognition.router)
app.include_router(attendance.router)


# Serve media (enrolled face crops, attendance snapshots)
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")

# Serve frontend assets
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}
