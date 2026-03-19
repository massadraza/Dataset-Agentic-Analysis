import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import mlflow
import shutil
from pathlib import Path

from model.cnn import SmallCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50
BATCH = 128
LR = 1e-3
PATIENCE = 5
SEEDS = [42, 7, 123]

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])
transform_val = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])

Path("checkpoints").mkdir(exist_ok=True)

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("cifar10-classifier")

seed_results = {}

for seed in SEEDS:
    torch.manual_seed(seed)
    print(f"\n=== Training with seed={seed} ===")

    train_ds = datasets.CIFAR10("data/", train=True, download=True, transform=transform_train)
    val_ds = datasets.CIFAR10("data/", train=False, download=True, transform=transform_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=4)

    model = SmallCNN().to(DEVICE)
    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_acc, patience_count = 0.0, 0
    ckpt_path = f"checkpoints/model_seed{seed}.pt"

    with mlflow.start_run(run_name=f"seed-{seed}") as run:
        mlflow.log_params({
            "lr": LR,
            "batch_size": BATCH,
            "epochs": EPOCHS,
            "seed": seed,
            "optimizer": "adam",
        })

        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_loss = 0.0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            scheduler.step()
            train_loss /= len(train_loader)

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                    preds = model(imgs).argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            val_acc = correct / total

            mlflow.log_metric("val_accuracy", val_acc, step=epoch)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            print(f"  Epoch {epoch:02d} | val_acc={val_acc:.4f} | train_loss={train_loss:.4f}")

            if val_acc > best_acc:
                best_acc = val_acc
                patience_count = 0
                torch.save(model, ckpt_path)
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break

        mlflow.log_artifact(ckpt_path, artifact_path="model")
        seed_results[seed] = {"best_val_acc": best_acc, "run_id": run.info.run_id}
        print(f"  Seed {seed} best_val_acc={best_acc:.4f}")

# Pick the best seed and copy to checkpoints/model.pt
best_seed = max(seed_results, key=lambda s: seed_results[s]["best_val_acc"])
best_acc = seed_results[best_seed]["best_val_acc"]
shutil.copy(f"checkpoints/model_seed{best_seed}.pt", "checkpoints/model.pt")
print(f"\nBest seed: {best_seed} (val_acc={best_acc:.4f}) -> checkpoints/model.pt")

# Log summary run
with mlflow.start_run(run_name="summary-best-seed") as run:
    mlflow.log_params({"best_seed": best_seed})
    mlflow.log_metric("best_val_acc", best_acc)
    mlflow.log_artifact("checkpoints/model.pt", artifact_path="model")
    print(f"Summary run_id: {run.info.run_id}")
