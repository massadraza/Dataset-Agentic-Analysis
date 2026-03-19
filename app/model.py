import torch
from torchvision import transforms
from PIL import Image
import io

_model = None
MODEL_VERSION = "1.0.0"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def get_model():
    global _model
    if _model is None:
        _model = torch.load("checkpoints/model.pt", map_location="cpu")
        _model.eval()
    return _model


TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])


def predict(image_bytes: bytes) -> dict:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        logits = get_model()(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    top3_vals, top3_idx = probs.topk(3)
    return {
        "class": CLASSES[top3_idx[0].item()],
        "confidence": round(top3_vals[0].item(), 4),
        "top3": [
            {"class": CLASSES[i.item()], "confidence": round(v.item(), 4)}
            for v, i in zip(top3_vals, top3_idx)
        ],
    }
