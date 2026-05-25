import time
import uuid
from datetime import datetime, timedelta
from typing import List, Tuple

import numpy as np
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import ATTENDANCE_COOLDOWN_SECONDS, SNAPSHOT_DIR
from ..database import get_db
from ..face_engine import FaceEngine
from ..image_utils import crop_face, decode_dataurl, encode_jpeg
from ..models import Attendance, FaceEmbedding, User
from ..schemas import FaceBox, RecognizeResponse, Recognition

router = APIRouter(prefix="/api/recognize", tags=["recognition"])


class RecognizePayload(BaseModel):
    frame: str  # data-url
    source: str = "webcam"
    log_attendance: bool = True


def _load_gallery(db: Session) -> Tuple[List[Tuple[int, np.ndarray]], dict]:
    rows = db.query(FaceEmbedding.user_id, FaceEmbedding.vector).all()
    gallery = [(uid, np.frombuffer(vec, dtype=np.float32)) for uid, vec in rows]
    users = {u.id: u for u in db.query(User).all()}
    return gallery, users


def _should_log(db: Session, user_id: int) -> bool:
    cutoff = datetime.utcnow() - timedelta(seconds=ATTENDANCE_COOLDOWN_SECONDS)
    recent = (
        db.query(Attendance)
        .filter(Attendance.user_id == user_id, Attendance.timestamp >= cutoff)
        .first()
    )
    return recent is None


@router.post("", response_model=RecognizeResponse)
def recognize(payload: RecognizePayload, db: Session = Depends(get_db)):
    started = time.perf_counter()
    img = decode_dataurl(payload.frame)
    engine = FaceEngine.instance()
    faces = engine.analyze(img)

    gallery, users_by_id = _load_gallery(db)

    recognitions: List[Recognition] = []
    for face in faces:
        user_id, score = engine.best_match(face.embedding, gallery)
        x, y, w, h = face.box
        box = FaceBox(x=x, y=y, w=w, h=h)

        if user_id and user_id in users_by_id:
            u = users_by_id[user_id]
            attendance_marked = False
            if payload.log_attendance and _should_log(db, user_id):
                # save snapshot
                crop = crop_face(img, face.box)
                fname = f"att_{user_id}_{uuid.uuid4().hex[:8]}.jpg"
                fpath = SNAPSHOT_DIR / fname
                with open(fpath, "wb") as f:
                    f.write(encode_jpeg(crop, quality=80))
                rec = Attendance(
                    user_id=user_id,
                    confidence=score,
                    snapshot_path=f"/media/snapshots/{fname}",
                    source=payload.source,
                )
                db.add(rec)
                db.commit()
                attendance_marked = True
            recognitions.append(
                Recognition(
                    user_id=user_id,
                    name=u.name,
                    employee_id=u.employee_id,
                    confidence=score,
                    box=box,
                    matched=True,
                    attendance_marked=attendance_marked,
                )
            )
        else:
            recognitions.append(
                Recognition(
                    user_id=None,
                    name="Unknown",
                    employee_id=None,
                    confidence=score,
                    box=box,
                    matched=False,
                )
            )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return RecognizeResponse(
        faces_detected=len(faces),
        recognitions=recognitions,
        elapsed_ms=elapsed_ms,
    )
