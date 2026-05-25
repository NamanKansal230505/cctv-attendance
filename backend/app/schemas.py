from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class UserOut(BaseModel):
    id: int
    name: str
    employee_id: str
    role: str
    photo_path: Optional[str] = None
    created_at: datetime
    enrolled_samples: int = 0

    class Config:
        from_attributes = True


class FaceBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class Recognition(BaseModel):
    user_id: Optional[int] = None
    name: str
    employee_id: Optional[str] = None
    confidence: float
    box: FaceBox
    matched: bool
    attendance_marked: bool = False


class RecognizeResponse(BaseModel):
    faces_detected: int
    recognitions: List[Recognition]
    elapsed_ms: int


class AttendanceOut(BaseModel):
    id: int
    user_id: int
    user_name: str
    employee_id: str
    timestamp: datetime
    confidence: float
    snapshot_path: Optional[str] = None
    source: str

    class Config:
        from_attributes = True


class EnrollResponse(BaseModel):
    user: UserOut
    samples_added: int
    message: str


class StatsOut(BaseModel):
    total_users: int
    present_today: int
    total_attendance: int
    last_seen: Optional[datetime] = None
