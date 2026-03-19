import json
import time
import hashlib
from pathlib import Path
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

LOG_PATH = Path("logs/predictions.jsonl")
LOG_PATH.parent.mkdir(exist_ok=True)


def image_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:6]


class PredictionLogger(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path != "/api/predict" or request.method != "POST":
            return await call_next(request)

        body = await request.body()
        img_hash = image_hash(body)

        async def receive():
            return {"type": "http.request", "body": body}

        request._receive = receive

        start = time.time()
        response = await call_next(request)
        latency_ms = round((time.time() - start) * 1000, 2)

        resp_body = b""
        async for chunk in response.body_iterator:
            resp_body += chunk

        try:
            data = json.loads(resp_body)
            entry = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "image_hash": img_hash,
                "predicted_class": data.get("class"),
                "confidence": data.get("confidence"),
                "latency_ms": latency_ms,
            }
            with open(LOG_PATH, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass  # don't fail the request if logging fails

        return Response(
            content=resp_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )
