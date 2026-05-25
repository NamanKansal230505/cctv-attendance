from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Attendance, User
from ..schemas import AttendanceOut, StatsOut

router = APIRouter(prefix="/api/attendance", tags=["attendance"])


@router.get("", response_model=List[AttendanceOut])
def list_attendance(
    user_id: Optional[int] = None,
    date: Optional[str] = None,  # YYYY-MM-DD
    limit: int = Query(200, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    q = db.query(Attendance, User).join(User, Attendance.user_id == User.id)
    if user_id:
        q = q.filter(Attendance.user_id == user_id)
    if date:
        try:
            d = datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            raise HTTPException(400, "date must be YYYY-MM-DD")
        q = q.filter(Attendance.timestamp >= d, Attendance.timestamp < d + timedelta(days=1))
    q = q.order_by(Attendance.timestamp.desc()).limit(limit)
    out: List[AttendanceOut] = []
    for att, user in q.all():
        out.append(
            AttendanceOut(
                id=att.id,
                user_id=user.id,
                user_name=user.name,
                employee_id=user.employee_id,
                timestamp=att.timestamp,
                confidence=att.confidence,
                snapshot_path=att.snapshot_path,
                source=att.source,
            )
        )
    return out


@router.get("/stats", response_model=StatsOut)
def stats(db: Session = Depends(get_db)):
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    total_users = db.query(User).count()
    total_attendance = db.query(Attendance).count()
    present_today = (
        db.query(Attendance.user_id)
        .filter(Attendance.timestamp >= today)
        .distinct()
        .count()
    )
    last = db.query(Attendance).order_by(Attendance.timestamp.desc()).first()
    return StatsOut(
        total_users=total_users,
        present_today=present_today,
        total_attendance=total_attendance,
        last_seen=last.timestamp if last else None,
    )


@router.delete("/{att_id}")
def delete_attendance(att_id: int, db: Session = Depends(get_db)):
    rec = db.query(Attendance).filter(Attendance.id == att_id).first()
    if not rec:
        raise HTTPException(404, "Attendance record not found")
    db.delete(rec)
    db.commit()
    return {"deleted": att_id}
