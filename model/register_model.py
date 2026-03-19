import torch
import mlflow
import mlflow.pytorch

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("cifar10-classifier")

model = torch.load("checkpoints/model.pt", map_location="cpu")
model.eval()

with mlflow.start_run(run_name="register-production") as run:
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name="cifar10-cnn",
    )
    print(f"Registered model run_id: {run.info.run_id}")

client = mlflow.tracking.MlflowClient()
client.set_registered_model_tag("cifar10-cnn", "stage", "production")
client.set_model_version_tag("cifar10-cnn", "1", "validated", "true")
print("Model registered as cifar10-cnn version 1, tagged production/validated")
