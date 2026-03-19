import mlflow
from tabulate import tabulate

mlflow.set_tracking_uri("http://localhost:5000")
client = mlflow.tracking.MlflowClient()

experiment = client.get_experiment_by_name("cifar10-classifier")
if experiment is None:
    print("No experiment named 'cifar10-classifier' found. Run training first.")
else:
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.val_accuracy DESC"],
    )
    rows = [
        [
            r.info.run_id[:8],
            r.info.run_name,
            r.data.params.get("lr", "-"),
            r.data.params.get("seed", "-"),
            r.data.params.get("epochs", "-"),
            round(r.data.metrics.get("val_accuracy", 0), 4),
        ]
        for r in runs
    ]
    print(tabulate(rows, headers=["run_id", "name", "lr", "seed", "epochs", "val_accuracy"], tablefmt="grid"))
