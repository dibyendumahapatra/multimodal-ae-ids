"""Data loading, cleaning, z-score scaling, clipping, and sliding-window construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ModelConfig

# Metadata/identifier columns commonly found in CICIDS2017 that cause memorization
DROP_METADATA_COLS = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp",
    "source port",
    "src port",
}

# Canonical static-leaning flow descriptors in CICIDS2017 (27 features when present)
DEFAULT_STATIC_CANDIDATES = (
    "Destination Port",
    "Protocol",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Min Packet Length",
    "Max Packet Length",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Fwd Header Length",
    "Bwd Header Length",
)


@dataclass
class PreparedDataset:
    """Container holding train/test static matrices, dynamic windows, and binary labels."""

    x_static_train: np.ndarray
    x_dynamic_train: np.ndarray
    y_train: np.ndarray
    x_static_test: np.ndarray
    x_dynamic_test: np.ndarray
    y_test: np.ndarray
    static_cols: list[str]
    dynamic_cols: list[str]


def load_cicids_csvs(data_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate all CSV files from a CICIDS2017 directory."""
    csv_paths = sorted(Path(data_dir).glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    frames = []
    for path in csv_paths:
        df = pd.read_csv(path, low_memory=False)
        df.columns = [col.strip() for col in df.columns]
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined


def extract_binary_labels(df: pd.DataFrame, label_col: str = "Label") -> np.ndarray:
    """Map 'BENIGN' (case-insensitive) to 0 and any attack label to 1."""
    if label_col not in df.columns:
        raise KeyError(f"Expected label column '{label_col}' in DataFrame.")
    labels = df[label_col].astype(str).str.strip().str.upper()
    return (labels != "BENIGN").astype(np.int64).to_numpy()


def select_feature_columns(
    columns: Iterable[str],
    static_cols: Sequence[str] | None = None,
    dynamic_cols: Sequence[str] | None = None,
    static_dim: int = 27,
    dynamic_dim: int = 45,
    label_col: str = "Label",
) -> tuple[list[str], list[str]]:
    """Partition cleaned feature columns into static (27) and dynamic (45) sets."""
    available = [
        c for c in columns if c != label_col and c.lower() not in DROP_METADATA_COLS
    ]

    if static_cols is not None and dynamic_cols is not None:
        return list(static_cols), list(dynamic_cols)

    # Prefer known static descriptors when present; fill remaining up to static_dim
    chosen_static = [c for c in DEFAULT_STATIC_CANDIDATES if c in available][:static_dim]
    remaining = [c for c in available if c not in chosen_static]

    if len(chosen_static) < static_dim:
        needed = static_dim - len(chosen_static)
        chosen_static.extend(remaining[:needed])
        remaining = remaining[needed:]

    chosen_dynamic = remaining[:dynamic_dim]
    if len(chosen_static) != static_dim or len(chosen_dynamic) != dynamic_dim:
        raise ValueError(
            f"Expected {static_dim} static + {dynamic_dim} dynamic features, "
            f"got {len(chosen_static)} + {len(chosen_dynamic)} from {len(available)} columns."
        )
    return chosen_static, chosen_dynamic


def build_sliding_windows(
    x_static: np.ndarray,
    x_dynamic: np.ndarray,
    labels: np.ndarray,
    seq_len: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding windows of length `seq_len` over dynamic flows.

    Each window `[i : i + seq_len]` is paired with the static features and label
    of the flow at the end of the window (`i + seq_len - 1`).
    """
    n_samples = len(x_dynamic)
    if n_samples < seq_len:
        raise ValueError(
            f"Need at least seq_len={seq_len} samples to form windows, got {n_samples}."
        )

    # sliding_window_view produces (N - seq_len + 1, dynamic_dim, seq_len)
    windows = np.lib.stride_tricks.sliding_window_view(
        x_dynamic, window_shape=seq_len, axis=0
    )
    # Transpose to (N_windows, seq_len, dynamic_dim) matching (N, 10, 45)
    windows = np.transpose(windows, (0, 2, 1)).astype(np.float32, copy=True)
    aligned_static = x_static[seq_len - 1 :].astype(np.float32, copy=True)
    aligned_labels = labels[seq_len - 1 :].astype(np.int64, copy=True)
    return aligned_static, windows, aligned_labels


def preprocess_flows(
    df: pd.DataFrame,
    config: ModelConfig,
    static_cols: Sequence[str] | None = None,
    dynamic_cols: Sequence[str] | None = None,
    label_col: str = "Label",
) -> PreparedDataset:
    """Run cleaning, median imputation, stratified split, z-score, clipping, and windowing."""
    y = extract_binary_labels(df, label_col=label_col)
    s_cols, d_cols = select_feature_columns(
        df.columns,
        static_cols=static_cols,
        dynamic_cols=dynamic_cols,
        static_dim=config.static_dim,
        dynamic_dim=config.dynamic_dim,
        label_col=label_col,
    )

    ordered_cols = s_cols + d_cols
    x_all = (
        df[ordered_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float64)
    )

    # Stratified 80/20 split BEFORE fitting imputer or scaler to prevent data leakage
    x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
        x_all,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )

    # Train-only median imputation for NaN / former +/-inf entries
    train_medians = np.nanmedian(x_train_raw, axis=0)
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians)

    x_train_clean = np.where(np.isnan(x_train_raw), train_medians, x_train_raw)
    x_test_clean = np.where(np.isnan(x_test_raw), train_medians, x_test_raw)

    # Train-only z-score normalization
    mean = x_train_clean.mean(axis=0)
    std = x_train_clean.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    x_train_norm = np.clip((x_train_clean - mean) / std, config.clip_min, config.clip_max)
    x_test_norm = np.clip((x_test_clean - mean) / std, config.clip_min, config.clip_max)

    s_dim = config.static_dim
    xs_tr, xd_tr, y_tr = build_sliding_windows(
        x_train_norm[:, :s_dim], x_train_norm[:, s_dim:], y_train_raw, config.seq_len
    )
    xs_te, xd_te, y_te = build_sliding_windows(
        x_test_norm[:, :s_dim], x_test_norm[:, s_dim:], y_test_raw, config.seq_len
    )

    return PreparedDataset(
        x_static_train=xs_tr,
        x_dynamic_train=xd_tr,
        y_train=y_tr,
        x_static_test=xs_te,
        x_dynamic_test=xd_te,
        y_test=y_te,
        static_cols=s_cols,
        dynamic_cols=d_cols,
    )


def generate_synthetic_flows(
    n_samples: int = 2000,
    attack_ratio: float = 0.2,
    config: ModelConfig | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic 72-feature dataset mimicking benign and attack flows for demos/tests."""
    cfg = config or ModelConfig()
    rng = np.random.default_rng(seed)

    total_features = cfg.static_dim + cfg.dynamic_dim
    n_attacks = int(n_samples * attack_ratio)
    n_benign = n_samples - n_attacks

    benign_data = rng.normal(loc=0.0, scale=1.0, size=(n_benign, total_features))
    # Attacks combine shifted patterns with subtle boundary-overlapping components
    attack_data = rng.normal(loc=0.6, scale=1.8, size=(n_attacks, total_features))
    attack_data[:, cfg.static_dim : cfg.static_dim + 15] += 2.2

    data = np.vstack([benign_data, attack_data])
    labels = np.array(["BENIGN"] * n_benign + ["DDoS"] * n_attacks)

    perm = rng.permutation(n_samples)
    data = data[perm]
    labels = labels[perm]

    # Inject a few inf values to exercise median imputation
    if n_samples >= 10:
        data[0, 3] = np.inf
        data[5, cfg.static_dim + 2] = -np.inf

    col_names = [f"static_{i}" for i in range(cfg.static_dim)] + [
        f"dynamic_{i}" for i in range(cfg.dynamic_dim)
    ]
    df = pd.DataFrame(data, columns=col_names)
    df["Label"] = labels
    return df
