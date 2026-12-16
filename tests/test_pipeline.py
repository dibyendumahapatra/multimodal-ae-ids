"""Unit and integration tests for the Multi-Modal RLSTM-XLSTM IDS pipeline."""

from __future__ import annotations

import unittest

from src.config import ModelConfig

try:
    import numpy as np
    import torch

    from src.model import MultiModalAutoencoder
    from src.preprocess import generate_synthetic_flows, preprocess_flows
    from src.train import extract_31d_features, run_pipeline

    HAS_ML_DEPS = True
except ModuleNotFoundError:
    HAS_ML_DEPS = False


class TestConfig(unittest.TestCase):
    """Verify Table IV paper hyperparameters are accurately configured."""

    def test_table_iv_defaults(self) -> None:
        cfg = ModelConfig()
        self.assertEqual(cfg.static_dim, 27)
        self.assertEqual(cfg.dynamic_dim, 45)
        self.assertEqual(cfg.seq_len, 10)
        self.assertEqual(cfg.hidden_size, 64)
        self.assertEqual(cfg.num_recurrent_layers, 2)
        self.assertEqual(cfg.embedding_dim, 30)
        self.assertAlmostEqual(cfg.dropout, 0.3)
        self.assertEqual(cfg.ae_epochs, 50)
        self.assertEqual(cfg.rf_estimators, 200)
        self.assertEqual(cfg.rf_max_depth, 20)
        self.assertEqual(cfg.rf_class_weight, "balanced")
        self.assertEqual((cfg.clip_min, cfg.clip_max), (-10.0, 10.0))


@unittest.skipUnless(HAS_ML_DEPS, "Requires numpy, pandas, scikit-learn, and torch")
class TestPipeline(unittest.TestCase):
    """End-to-end verification of preprocessing, autoencoder shapes, and RF training."""

    def test_preprocessing_shapes_and_clipping(self) -> None:
        cfg = ModelConfig(ae_epochs=2)
        df = generate_synthetic_flows(n_samples=300, config=cfg)
        prepared = preprocess_flows(df, cfg)

        self.assertEqual(prepared.x_static_train.shape[1], 27)
        self.assertEqual(prepared.x_dynamic_train.shape[1:], (10, 45))
        self.assertEqual(prepared.x_static_test.shape[1], 27)
        self.assertEqual(prepared.x_dynamic_test.shape[1:], (10, 45))
        self.assertFalse(np.isnan(prepared.x_static_train).any())
        self.assertFalse(np.isnan(prepared.x_dynamic_test).any())
        self.assertGreaterEqual(float(prepared.x_dynamic_train.min()), -10.0)
        self.assertLessEqual(float(prepared.x_dynamic_train.max()), 10.0)

    def test_model_forward_and_ablation(self) -> None:
        for use_xlstm in (True, False):
            cfg = ModelConfig(use_xlstm=use_xlstm)
            model = MultiModalAutoencoder(cfg)
            xs = torch.randn(8, 27)
            xd = torch.randn(8, 10, 45)
            z, xs_hat, xd_hat = model(xs, xd)

            self.assertEqual(z.shape, (8, 30))
            self.assertEqual(xs_hat.shape, (8, 27))
            self.assertEqual(xd_hat.shape, (8, 10, 45))
            mse = model.per_sample_mse(xs, xd, xs_hat, xd_hat)
            self.assertEqual(mse.shape, (8,))

            v = extract_31d_features(
                model, xs.numpy(), xd.numpy(), batch_size=4, device=torch.device("cpu")
            )
            self.assertEqual(v.shape, (8, 31))

    def test_end_to_end_demo_run(self) -> None:
        cfg = ModelConfig(ae_epochs=2, rf_estimators=10, rf_max_depth=6)
        df = generate_synthetic_flows(n_samples=400, config=cfg)
        prepared = preprocess_flows(df, cfg)
        metrics = run_pipeline(prepared, cfg)
        self.assertGreater(metrics["accuracy"], 50.0)
        self.assertIn("f1", metrics)
        self.assertIn("auc", metrics)


if __name__ == "__main__":
    unittest.main()
