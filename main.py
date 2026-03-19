from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import time

from app.model import get_model
from app.routers import predict_router

from app.middleware import PredictionLogger


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="ML Image Classifier", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(PredictionLogger)

app.include_router(predict_router, prefix="/api")
