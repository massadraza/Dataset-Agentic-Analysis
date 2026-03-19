from pydantic import BaseModel
from typing import List


class Top3Item(BaseModel):
    class_name: str
    confidence: float


class PredictResponse(BaseModel):
    class_: str
    confidence: float
    top3: List[Top3Item]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    uptime: float
