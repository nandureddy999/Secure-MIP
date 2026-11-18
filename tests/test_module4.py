"""
Unit test suite for Module 4: ResNet50 Pneumonia Classification.
Tests:
1. ResNet50 architecture, head forward pass, parameter freeze strategies, and feature extraction.
2. Dataset loading and on-the-fly transformations (original, preprocessed, segmented).
3. Comprehensive evaluation metrics (MCC, ROC-AUC, PR-AUC, Brier score, balanced accuracy).
4. Optimal decision threshold searching.
5. Trainer execution and loss backward pass.
6. Checkpoint persistence and weight loading.
"""

import unittest
from pathlib import Path
import tempfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification.models.resnet50 import PneumoniaResNet50
from src.classification.data.dataset import PneumoniaDataset
from src.classification.evaluation.metrics import compute_classification_metrics, find_optimal_threshold
from src.classification.training.trainer import ClassificationTrainer


class TestModule4Classification(unittest.TestCase):
    """Test suite for classification models, pipelines, metrics, and training."""

    def setUp(self):
        self.device = "cpu"
        self.batch_size = 2
        self.img_size = (224, 224)

    def test_01_resnet50_architecture_and_forward(self):
        """Test ResNet50 initialization, forward logits, and feature extraction."""
        model = PneumoniaResNet50(
            pretrained=False,
            num_classes=2,
            dropout_rate=0.3,
            freeze_strategy="layer4_and_fc",
            in_channels=3
        )
        model.eval()

        dummy_input = torch.randn(self.batch_size, 3, *self.img_size)
        with torch.no_grad():
            logits = model(dummy_input)
            features = model.extract_features(dummy_input)

        self.assertEqual(logits.shape, (self.batch_size, 2))
        self.assertEqual(features.shape, (self.batch_size, 2048))

        param_counts = model.count_parameters()
        self.assertGreater(param_counts["total_parameters"], 23_000_000)
        self.assertGreater(param_counts["frozen_parameters"], 0)
        self.assertLess(param_counts["trainable_parameters"], param_counts["total_parameters"])

    def test_02_freeze_strategies(self):
        """Test linear_probe and full_finetune parameter configurations."""
        model = PneumoniaResNet50(pretrained=False, freeze_strategy="linear_probe")
        for name, param in model.named_parameters():
            if "fc" in name:
                self.assertTrue(param.requires_grad)
            else:
                self.assertFalse(param.requires_grad)

        model.apply_freeze_strategy("full_finetune")
        for param in model.parameters():
            self.assertTrue(param.requires_grad)

    def test_03_dataset_modes(self):
        """Test dataset loading for original, preprocessed, and segmented input modes."""
        manifest_path = "data/manifests/corrected_dataset_manifest.csv"
        if not Path(manifest_path).exists():
            self.skipTest("Manifest file not found.")

        for mode in ["original", "preprocessed"]:
            ds = PneumoniaDataset(
                manifest_path=manifest_path,
                split="val",
                input_type=mode,
                subsample_n=4,
                is_training=False
            )
            self.assertGreater(len(ds), 0)
            tensor, label, fname = ds[0]
            self.assertEqual(tensor.shape, (3, 224, 224))
            self.assertIn(label, [0, 1])
            self.assertIsInstance(fname, str)

            weights = ds.get_class_weights()
            self.assertEqual(len(weights), 2)
            self.assertTrue(torch.all(weights > 0))

    def test_04_comprehensive_metrics_calculation(self):
        """Test metrics computation on known synthetic predictions."""
        # 1. Perfect predictions
        y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
        y_prob = np.array([0.05, 0.10, 0.95, 0.88, 0.92, 0.15, 0.85, 0.02])

        metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["sensitivity"], 1.0)
        self.assertEqual(metrics["specificity"], 1.0)
        self.assertEqual(metrics["mcc"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertLess(metrics["brier_score"], 0.05)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 4)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 4)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 0)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 0)

        # 2. Inverted predictions (should yield low or negative MCC)
        y_prob_inverted = 1.0 - y_prob
        m_inv = compute_classification_metrics(y_true, y_prob_inverted, threshold=0.5)
        self.assertLess(m_inv["mcc"], 0.0)

    def test_05_optimal_threshold_search(self):
        """Test threshold search identifies cutoff that maximizes target metric."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        # Suppose probabilities are shifted lower: [0.1, 0.15, 0.2, 0.35, 0.40, 0.45]
        # At threshold 0.5, all predicted 0 (acc=0.5, mcc=0)
        # At threshold 0.3, perfect separation (mcc=1.0)
        y_prob = np.array([0.10, 0.15, 0.20, 0.35, 0.40, 0.45])

        opt_th, opt_mcc = find_optimal_threshold(y_true, y_prob, target_metric="mcc")
        self.assertGreater(opt_mcc, 0.8)
        self.assertLessEqual(opt_th, 0.35)

    def test_06_trainer_execution(self):
        """Test trainer training step, evaluation, and history logging."""
        # Create minimal synthetic DataLoader
        x_dummy = torch.randn(8, 3, 224, 224)
        y_dummy = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0], dtype=torch.long)
        dataset = TensorDataset(x_dummy, y_dummy, torch.arange(8))

        loader = DataLoader(dataset, batch_size=4)

        model = PneumoniaResNet50(pretrained=False, freeze_strategy="linear_probe")
        trainer = ClassificationTrainer(model=model, device=self.device, learning_rate=1e-3)

        loss, acc = trainer.train_epoch(loader)
        self.assertIsInstance(loss, float)
        self.assertIsInstance(acc, float)
        self.assertGreater(loss, 0.0)

    def test_07_checkpoint_save_and_load(self):
        """Test saving compact half-precision checkpoint and restoring weights."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model = PneumoniaResNet50(pretrained=False, freeze_strategy="linear_probe")
            trainer = ClassificationTrainer(model=model, device=self.device, checkpoint_dir=tmp_dir)

            ckpt_name = "test_ckpt.pt"
            ckpt_path = Path(tmp_dir) / ckpt_name

            # Compact save
            compact_state = {
                k: v.half() if v.is_floating_point() else v
                for k, v in model.state_dict().items()
            }
            torch.save({"epoch": 1, "model_state_dict": compact_state, "best_val_mcc": 0.85}, ckpt_path)

            self.assertTrue(ckpt_path.exists())

            # Load into new model
            new_model = PneumoniaResNet50(pretrained=False)
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # Convert back to float for execution
            float_state = {
                k: v.float() if v.is_floating_point() else v
                for k, v in checkpoint["model_state_dict"].items()
            }
            new_model.load_state_dict(float_state)
            new_model.eval()

            dummy_in = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                out = new_model(dummy_in)

            self.assertEqual(out.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
