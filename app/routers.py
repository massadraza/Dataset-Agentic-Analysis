from fastapi import APIRouter, UploadFile, File, HTTPException, Request
import time
from app.model import predict, MODEL_VERSION

predict_router = APIRouter()


@predict_router.post("/predict")
async def run_predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 10MB)")
    try:
        result = predict(image_bytes)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model failure: {str(e)}")


@predict_router.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "uptime": round(time.time() - request.app.state.start_time, 2),
    }
