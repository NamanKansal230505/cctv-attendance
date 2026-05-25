from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import DATA_DIR
from ..database import get_db
from ..models import FaceEmbedding, User
from ..schemas import UserOut

router = APIRouter(prefix="/api/users", tags=["users"])


def _to_out(user: User, sample_count: int) -> UserOut:
    return UserOut(
        id=user.id,
        name=user.name,
        employee_id=user.employee_id,
        role=user.role or "Employee",
        photo_path=user.photo_path,
        created_at=user.created_at,
        enrolled_samples=sample_count,
    )


@router.get("", response_model=List[UserOut])
def list_users(db: Session = Depends(get_db)):
    rows = (
        db.query(User, func.count(FaceEmbedding.id))
        .outerjoin(FaceEmbedding, FaceEmbedding.user_id == User.id)
        .group_by(User.id)
        .order_by(User.created_at.desc())
        .all()
    )
    return [_to_out(u, c) for u, c in rows]


@router.delete("/{user_id}")
def delete_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(404, "User not found")
    # remove photo file
    if user.photo_path and user.photo_path.startswith("/media/"):
        try:
            p = DATA_DIR / user.photo_path[len("/media/"):]
            if p.exists():
                p.unlink()
        except Exception:
            pass
    db.delete(user)
    db.commit()
    return {"deleted": user_id}
