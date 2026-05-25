import uuid
from typing import List

import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import ENROLL_DIR
from ..database import get_db
from ..face_engine import FaceEngine
from ..image_utils import crop_face, decode_dataurl, encode_jpeg
from ..models import FaceEmbedding, User
from ..schemas import EnrollResponse, UserOut

router = APIRouter(prefix="/api/enroll", tags=["enrollment"])


class EnrollPayload(BaseModel):
    name: str
    employee_id: str
    role: str = "Employee"
    frames: List[str]  # data-url images


@router.post("", response_model=EnrollResponse)
def enroll(payload: EnrollPayload, db: Session = Depends(get_db)):
    name = payload.name.strip()
    emp_id = payload.employee_id.strip()
    if not name or not emp_id:
        raise HTTPException(400, "Name and employee ID are required")
    if not payload.frames:
        raise HTTPException(400, "No frames provided")

    engine = FaceEngine.instance()
    embeddings: List[np.ndarray] = []
    best_crop = None
    best_score = -1.0

    for frame_data in payload.frames:
        try:
            img = decode_dataurl(frame_data)
        except Exception:
            continue
        faces = engine.analyze(img)
        if not faces:
            continue
        # take the largest face per frame (closest to camera)
        face = max(faces, key=lambda f: f.box[2] * f.box[3])
        embeddings.append(face.embedding)
        if face.score > best_score:
            best_score = face.score
            best_crop = crop_face(img, face.box)

    if not embeddings:
        raise HTTPException(
            422, "No face detected in the provided frames. Improve lighting and face the camera."
        )

    user = db.query(User).filter(User.employee_id == emp_id).first()
    created = False
    if not user:
        user = User(name=name, employee_id=emp_id, role=payload.role or "Employee")
        db.add(user)
        db.flush()
        created = True
    else:
        user.name = name
        user.role = payload.role or user.role

    # save photo (best face crop)
    if best_crop is not None:
        fname = f"{user.id}_{uuid.uuid4().hex[:8]}.jpg"
        fpath = ENROLL_DIR / fname
        with open(fpath, "wb") as f:
            f.write(encode_jpeg(best_crop, quality=90))
        user.photo_path = f"/media/enrollments/{fname}"

    for emb in embeddings:
        db.add(FaceEmbedding(user_id=user.id, vector=engine.vector_to_bytes(emb)))

    db.commit()
    db.refresh(user)

    total_samples = db.query(FaceEmbedding).filter(FaceEmbedding.user_id == user.id).count()
    return EnrollResponse(
        user=UserOut(
            id=user.id,
            name=user.name,
            employee_id=user.employee_id,
            role=user.role,
            photo_path=user.photo_path,
            created_at=user.created_at,
            enrolled_samples=total_samples,
        ),
        samples_added=len(embeddings),
        message=("Enrolled new user" if created else "Added samples to existing user"),
    )
