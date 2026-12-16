"""Two-stage training pipeline: Benign-only Autoencoder + 31-D Random Forest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.config import ModelConfig
from src.model import MultiModalAutoencoder
from src.preprocess import (
    PreparedDataset,
    generate_synthetic_flows,
    load_cicids_csvs,
    preprocess_flows,
)


def train_autoencoder(
    model: MultiModalAutoencoder,
    x_static_benign: np.ndarray,
    x_dynamic_benign: np.ndarray,
    config: ModelConfig,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Stage 1: Train the multi-modal autoencoder solely on benign traffic."""
    n_total = len(x_static_benign)
    n_val = max(1, int(n_total * config.val_fraction))
    n_train = n_total - n_val

    rng = np.random.default_rng(config.random_state)
    perm = rng.permutation(n_total)
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_ds = TensorDataset(
        torch.from_numpy(x_static_benign[train_idx]),
        torch.from_numpy(x_dynamic_benign[train_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_static_benign[val_idx]),
        torch.from_numpy(x_dynamic_benign[val_idx]),
    )

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    train_losses, val_losses = [], []
    model.to(device)

    for epoch in range(1, config.ae_epochs + 1):
        model.train()
        running_loss = 0.0
        for xs, xd in train_loader:
            xs, xd = xs.to(device), xd.to(device)
            optimizer.zero_grad()
            _, xs_hat, xd_hat = model(xs, xd)
            loss = model.per_sample_mse(xs, xd, xs_hat, xd_hat).mean()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(xs)

        epoch_train_loss = running_loss / n_train
        train_losses.append(epoch_train_loss)

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xs, xd in val_loader:
                xs, xd = xs.to(device), xd.to(device)
                _, xs_hat, xd_hat = model(xs, xd)
                loss = model.per_sample_mse(xs, xd, xs_hat, xd_hat).mean()
                val_running += loss.item() * len(xs)

        epoch_val_loss = val_running / n_val
        val_losses.append(epoch_val_loss)
        print(
            f"Epoch {epoch:02d}/{config.ae_epochs:02d} | "
            f"Train Loss: {epoch_train_loss:.5f} | Val Loss: {epoch_val_loss:.5f}"
        )

    return train_losses, val_losses


@torch.no_grad()
def extract_31d_features(
    model: MultiModalAutoencoder,
    x_static: np.ndarray,
    x_dynamic: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Extract v_i = [z_i ; L_i] in R^31 (Equation 3) for downstream Random Forest."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_static), torch.from_numpy(x_dynamic)),
        batch_size=batch_size,
        shuffle=False,
    )

    chunks = []
    for xs, xd in loader:
        xs, xd = xs.to(device), xd.to(device)
        z, xs_hat, xd_hat = model(xs, xd)
        mse = model.per_sample_mse(xs, xd, xs_hat, xd_hat).unsqueeze(1)
        v = torch.cat([z, mse], dim=1)  # (batch, 31)
        chunks.append(v.cpu().numpy())

    return np.vstack(chunks)


def run_pipeline(data: PreparedDataset, config: ModelConfig) -> dict[str, float]:
    """Execute full Stage 1 (Autoencoder) + Stage 2 (Random Forest) pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalAutoencoder(config)

    # Filter training set to benign flows only (label == 0)
    benign_mask = data.y_train == 0
    print(
        f"Training Autoencoder on {benign_mask.sum():,} benign flows "
        f"(XLSTM={'ON' if config.use_xlstm else 'OFF'})..."
    )
    train_autoencoder(
        model,
        data.x_static_train[benign_mask],
        data.x_dynamic_train[benign_mask],
        config,
        device,
    )

    print("Extracting 31-D embeddings + reconstruction errors...")
    v_train = extract_31d_features(
        model, data.x_static_train, data.x_dynamic_train, config.batch_size, device
    )
    v_test = extract_31d_features(
        model, data.x_static_test, data.x_dynamic_test, config.batch_size, device
    )

    print("Training Random Forest on 31-D representations...")
    rf = RandomForestClassifier(
        n_estimators=config.rf_estimators,
        max_depth=config.rf_max_depth,
        class_weight=config.rf_class_weight,
        random_state=config.random_state,
        n_jobs=-1,
    )
    rf.fit(v_train, data.y_train)

    y_pred = rf.predict(v_test)
    y_prob = rf.predict_proba(v_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(data.y_test, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": float(accuracy_score(data.y_test, y_pred) * 100.0),
        "precision": float(precision_score(data.y_test, y_pred, zero_division=0) * 100.0),
        "recall": float(recall_score(data.y_test, y_pred, zero_division=0) * 100.0),
        "f1": float(f1_score(data.y_test, y_pred, zero_division=0) * 100.0),
        "auc": float(roc_auc_score(data.y_test, y_prob)),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "tn": int(tn),
    }

    print("\n=== Held-Out Test Evaluation ===")
    print(
        f"Accuracy: {metrics['accuracy']:.2f}% | "
        f"Precision: {metrics['precision']:.2f}% | "
        f"Recall: {metrics['recall']:.2f}% | "
        f"F1-Score: {metrics['f1']:.2f}% | "
        f"ROC-AUC: {metrics['auc']:.4f}"
    )
    print(f"Confusion Counts -> FP: {fp:,} | FN: {fn:,} | TP: {tp:,} | TN: {tn:,}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Modal RLSTM-XLSTM Autoencoder + Random Forest IDS"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing CICIDS2017 CSV files.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end pipeline on synthetic flow data (no CSV download needed).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Autoencoder epochs.")
    parser.add_argument(
        "--no-xlstm",
        action="store_true",
        help="Run Version 6 ablation (replace XLSTM with RLSTM).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ModelConfig(ae_epochs=args.epochs, use_xlstm=not args.no_xlstm)

    if args.demo:
        df = generate_synthetic_flows(n_samples=2500, config=config)
    elif args.data_dir is not None:
        df = load_cicids_csvs(args.data_dir)
    else:
        raise SystemExit("Provide either --data-dir <path_to_csvs> or --demo.")

    prepared = preprocess_flows(df, config)
    run_pipeline(prepared, config)


if __name__ == "__main__":
    main()
