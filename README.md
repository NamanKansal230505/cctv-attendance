# Sentinel — CCTV Attendance

A face-recognition attendance system that runs against any video source. Built to be
mounted on the same machine (or a small NUC) that already talks to your CCTV — no
dedicated GPU box required.

## What's inside

- **Face engine**: InsightFace `buffalo_l` — SCRFD-10G detector + ArcFace ResNet50 512-D
  embeddings. State-of-the-art accuracy (~99.83% on LFW) and a detector tuned for
  small faces, which is what you need when people are walking past at distance.
- **Backend**: FastAPI + SQLite + SQLAlchemy. Cosine-similarity matching against an
  in-memory gallery rebuilt on every request (fast enough for thousands of people;
  swap in FAISS later if you go bigger).
- **Frontend**: Single-page Tailwind + Alpine.js dashboard served by FastAPI. Dark,
  glassy, modern. No Node / build step.

## Quick start

**Prerequisite**: Python 3.10–3.12 from python.org (tick "Add to PATH" on Windows).

| Platform | Command |
|---|---|
| Windows | double-click **`run.bat`** |
| macOS / Linux | `chmod +x run.sh && ./run.sh` |

That's it. The script creates the venv, installs deps, downloads the SCRFD + ArcFace
models on first boot (~275 MB to `~/.insightface/models/buffalo_l/`), starts the
server on port 8000, and opens your default browser as soon as it's ready. Re-run
the same command to hot-restart — it kills any existing instance on :8000 first.

## Sharing this project

Everything in the source tree is portable — no absolute paths in code. To ship a
clean copy to someone else, **exclude** these regenerable folders:

- `.venv/` — Python virtualenv with absolute paths baked in. Recipient's `run.bat`
  / `run.sh` will rebuild it.
- `backend/data/` — your enrolled faces, attendance history, snapshots. Only ship
  if you specifically want to give them your data.
- `*.log`, `__pycache__/`, `.claude/` — build / IDE / debugging junk.

All of the above are already in `.gitignore`. If you're zipping by hand:

```powershell
# Windows
Compress-Archive -Path backend, frontend, run.bat, run.sh, README.md, .gitignore -DestinationPath sentinel.zip

# macOS / Linux
zip -r sentinel.zip backend frontend run.bat run.sh README.md .gitignore -x '**/__pycache__/*'
```

## Using it

- **Enroll** → enter name + employee ID → "Capture & Enroll". Move your head slowly so
  it grabs 6+ angles. You can re-enroll the same employee ID to add more samples.
- **Live Detect** → "Start Detection". Bounding boxes appear in real time; matches log
  attendance automatically (rate-limited to once per person per 5 min).
- **Attendance** → filter by date or person, export to CSV.
- **Team** → manage enrolled people.

## Tuning for long-range CCTV

The defaults are tuned for webcams. For an actual ceiling-mounted CCTV feed where
faces are small, edit `backend/app/config.py`:

```python
DETECTOR_INPUT_SIZE = (1280, 1280)   # was (640, 640) — picks up faces ~2× farther
DETECTION_THRESHOLD = 0.4            # was 0.5 — more recall, slightly more false positives
RECOGNITION_THRESHOLD = 0.38         # was 0.42 — looser matches for low-res faces
```

Bigger input = slower per frame. On CPU you'll get ~5–8 fps at 640, ~1–2 fps at 1280.
On GPU (see below) it's effectively free.

## GPU acceleration

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

Then in `backend/app/face_engine.py`, change:

```python
providers=["CPUExecutionProvider"]     →   providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
ctx_id=-1                              →   ctx_id=0
```

## Connecting a real CCTV camera (RTSP)

The webcam path uses the browser. To pull from an RTSP stream on the server, add this
to `backend/app/rtsp_worker.py` (sketch — wire it up from `main.py` lifespan):

```python
import cv2, time
from .database import SessionLocal
from .face_engine import FaceEngine
from .routes.recognition import _load_gallery, _should_log
from .models import Attendance

def run_rtsp(url: str):
    cap = cv2.VideoCapture(url)
    engine = FaceEngine.instance()
    while True:
        ok, frame = cap.read()
        if not ok: time.sleep(0.5); continue
        faces = engine.analyze(frame)
        if not faces: continue
        with SessionLocal() as db:
            gallery, users = _load_gallery(db)
            for f in faces:
                uid, score = engine.best_match(f.embedding, gallery)
                if uid and _should_log(db, uid):
                    db.add(Attendance(user_id=uid, confidence=score, source="cctv"))
                    db.commit()
```

Then launch it in a background thread from FastAPI's lifespan, parameterised by your
camera URL (e.g. `rtsp://user:pass@192.168.1.50:554/stream1`).

## Project layout

```
CCTV Attendance/
├── backend/
│   ├── app/
│   │   ├── main.py            FastAPI app + static mounts
│   │   ├── config.py          tunables
│   │   ├── database.py        SQLAlchemy engine
│   │   ├── models.py          User, FaceEmbedding, Attendance
│   │   ├── schemas.py         pydantic DTOs
│   │   ├── face_engine.py     InsightFace wrapper (SCRFD + ArcFace)
│   │   ├── image_utils.py     dataurl/jpeg helpers
│   │   └── routes/            enrollment, recognition, attendance, users
│   ├── requirements.txt
│   └── data/                  SQLite + media (auto-created)
├── frontend/
│   ├── index.html             single-page UI
│   └── assets/                app.js, app.css, avatar.svg
├── setup.bat
├── run.bat
└── README.md
```

## API surface

| Method | Path                       | Purpose                                |
|--------|----------------------------|----------------------------------------|
| POST   | `/api/enroll`              | enroll a person from N base64 frames   |
| POST   | `/api/recognize`           | identify faces in a frame, log attendance |
| GET    | `/api/users`               | list enrolled people                   |
| DELETE | `/api/users/{id}`          | remove a person                        |
| GET    | `/api/attendance`          | filter by `user_id`, `date`            |
| GET    | `/api/attendance/stats`    | dashboard counters                     |
| DELETE | `/api/attendance/{id}`     | delete a record                        |

Open <http://localhost:8000/docs> for the interactive OpenAPI explorer.

## Notes

- All timestamps are stored in UTC; the UI converts to local time on display.
- The recognition gallery is reloaded on every request. For >10k enrolled people,
  swap to FAISS (the embeddings already live as float32 BLOBs in SQLite).
- Snapshots live at `backend/data/snapshots/`. Delete safely — DB rows just lose
  their thumbnail.
