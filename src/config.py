"""Hyperparameters and configuration matching Table IV of the paper."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for preprocessing, RLSTM-XLSTM autoencoder, and Random Forest."""

    # Feature & sequence dimensions (Table IV)
    static_dim: int = 27
    dynamic_dim: int = 45
    seq_len: int = 10

    # Autoencoder architecture
    hidden_size: int = 64
    num_recurrent_layers: int = 2
    embedding_dim: int = 30
    dropout: float = 0.3
    use_xlstm: bool = True  # Set False to reproduce Version 6 ablation (RLSTM only)

    # Autoencoder optimization
    ae_epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    val_fraction: float = 0.1

    # Random Forest classifier
    rf_estimators: int = 200
    rf_max_depth: int = 20
    rf_class_weight: str = "balanced"

    # Preprocessing
    test_size: float = 0.2
    clip_min: float = -10.0
    clip_max: float = 10.0
    random_state: int = 42
