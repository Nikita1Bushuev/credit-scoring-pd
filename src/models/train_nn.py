import argparse
import json
import random
from pathlib import Path

import joblib
import mlflow
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.nn_model import CreditScoringMLP, to_float32_array
from src.models.pipeline import create_preprocessor
from src.models.train import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, load_data

RANDOM_STATE = 42


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).to(device)
        probs = torch.sigmoid(model(batch)).squeeze(1).cpu().numpy()
        preds.append(probs)
    return np.concatenate(preds, axis=0)


def train_nn(
    data_dir: str = "data/processed",
    models_dir: str = "models",
    reports_dir: str = "reports",
    threshold: float = 0.3,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.25,
    patience: int = 7,
) -> dict:
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_nn] Using device: {device}")

    X_train_full, y_train_full, X_test_df, y_test_s = load_data(data_dir)
    X_tr_df, X_val_df, y_tr_s, y_val_s = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    preprocessor = create_preprocessor()
    X_tr = to_float32_array(preprocessor.fit_transform(X_tr_df))
    X_val = to_float32_array(preprocessor.transform(X_val_df))
    X_test = to_float32_array(preprocessor.transform(X_test_df))

    y_tr = y_tr_s.to_numpy(dtype=np.float32)
    y_val = y_val_s.to_numpy(dtype=np.float32)
    y_test = y_test_s.to_numpy(dtype=np.int64)

    input_dim = X_tr.shape[1]
    hidden_dims = [256, 256, 128, 64]
    print(f"[train_nn] Input dim: {input_dim} | Train: {len(X_tr)} | Val: {len(X_val)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = CreditScoringMLP(
        input_dim=input_dim,
        hidden_dims=tuple(hidden_dims),
        dropout=dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_auc = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        train_loss = total_loss / len(X_tr)
        val_proba = predict_probabilities(model, X_val, device)
        val_auc = roc_auc_score(y_val, val_proba)
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            print(
                f"[train_nn] Epoch {epoch:02d}/{epochs} | "
                f"loss={train_loss:.4f} | val_auc={val_auc:.4f} | "
                f"best_val_auc={best_val_auc:.4f}"
            )

        if epochs_no_improve >= patience:
            print(f"[train_nn] Early stopping triggered at epoch {epoch}")
            break

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.to(device)

    y_proba = predict_probabilities(model, X_test, device)
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "best_val_auc": float(best_val_auc),
    }

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    preprocessor_file = models_path / "nn_preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_file)

    checkpoint_file = models_path / "credit_nn.pt"
    torch.save(
        {
            "state_dict": best_state_dict,
            "input_dim": int(input_dim),
            "hidden_dims": hidden_dims,
            "dropout": float(dropout),
            "threshold": float(threshold),
        },
        checkpoint_file,
    )

    metrics_file = reports_path / f"metrics_nn_th{threshold}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"pytorch_mlp_th{threshold}"):
        mlflow.log_params(
            {
                "model_type": "pytorch_mlp",
                "input_dim": input_dim,
                "hidden_dims": str(hidden_dims),
                "dropout": dropout,
                "lr": lr,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "threshold": threshold,
                "device": str(device),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(checkpoint_file), artifact_path="model")
        mlflow.log_artifact(str(preprocessor_file), artifact_path="model")

    print(f"\n[pytorch_mlp th={threshold}] Test ROC-AUC: {metrics['roc_auc']:.4f}")
    print(classification_report(y_test, y_pred, target_names=["no default", "default"]))
    print(f"[train_nn] Saved checkpoint: {checkpoint_file}")
    print(f"[train_nn] Saved preprocessor: {preprocessor_file}")
    print(f"[train_nn] Saved metrics: {metrics_file}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch MLP for credit scoring.")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    train_nn(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        threshold=args.threshold,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
