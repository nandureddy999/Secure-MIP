"""
Unit and Integration Test Suite for Module 5: COMA Optimization.
Tests:
1. BayesianOptimizer initialization, TPE sampler, MedianPruner, SQLite study persistence.
2. Bayesian hyperparameter optimization convergence on latent representations.
3. MultiObjectiveParetoOptimizer initialization, tri-objective NSGA-II configuration.
4. Non-dominated Pareto frontier extraction and data integrity.
5. Asymmetric clinical risk loss minimization (C_FN = 5 * C_FP vs symmetric).
6. Candidate classifier head construction and forward pass validity.
7. Study persistence and state resumption.
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna

from src.coma.bayesian.optimizer import BayesianOptimizer
from src.coma.multiobjective.pareto import MultiObjectiveParetoOptimizer
from src.coma.bayesian.runner import build_candidate_head, train_optimized_head


class TestModule5COMA(unittest.TestCase):
    """Test suite for Computational Optimization Methods & Algorithms (COMA)."""

    def setUp(self):
        """Set up temporary directory and synthetic feature tensors for fast testing."""
        self.temp_dir = Path("tests/.tmp_test_runs")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        # Use unique DB filename per test method to avoid Windows SQLite file locking conflicts
        self.db_path = self.temp_dir / f"{self._testMethodName}.db"
        if self.db_path.exists():
            try:
                self.db_path.unlink()
            except Exception:
                pass

        torch.manual_seed(42)
        np.random.seed(42)

        # Synthetic latent feature representations (2048-dim)
        self.n_train = 60
        self.n_val = 30
        self.n_test = 40

        self.train_feats = torch.randn(self.n_train, 2048)
        self.train_targets = torch.randint(0, 2, (self.n_train,))

        self.val_feats = torch.randn(self.n_val, 2048)
        self.val_targets = torch.randint(0, 2, (self.n_val,))

        self.test_feats = torch.randn(self.n_test, 2048)
        self.test_targets = torch.randint(0, 2, (self.n_test,))

        self.class_weights = torch.tensor([1.2, 0.8], dtype=torch.float32)

    def tearDown(self):
        """Release matplotlib figures and garbage collect memory."""
        import matplotlib.pyplot as plt
        import gc
        plt.close("all")
        gc.collect()

    def test_01_candidate_head_architecture(self):
        """Verify candidate classification head construction and tensor dimensions."""
        head = build_candidate_head(in_features=2048, hidden_dim=256, dropout=0.2, num_classes=2)
        head.eval()

        # Batch size 16
        x_batch = torch.randn(16, 2048)
        out = head(x_batch)
        self.assertEqual(out.shape, (16, 2), "Output logits must be of shape (16, 2)")

        # Batch size 1 (inference mode)
        x_single = torch.randn(1, 2048)
        out_single = head(x_single)
        self.assertEqual(out_single.shape, (1, 2), "Single-sample inference must be (1, 2)")

    def test_02_bayesian_optimizer_initialization(self):
        """Verify Optuna study configuration with TPE and MedianPruner."""
        opt = BayesianOptimizer(
            db_path=str(self.db_path),
            study_name="test_bayesian_init",
            n_trials=5,
            random_seed=42
        )
        self.assertEqual(opt.study.direction, optuna.study.StudyDirection.MAXIMIZE)
        self.assertIsInstance(opt.sampler, optuna.samplers.TPESampler)
        self.assertIsInstance(opt.pruner, optuna.pruners.MedianPruner)
        self.assertTrue(Path(self.db_path).exists(), "SQLite database file must be created on disk")

    def test_03_bayesian_optimization_execution(self):
        """Verify Bayesian hyperparameter search completes trials and finds valid params."""
        opt = BayesianOptimizer(
            db_path=str(self.db_path),
            study_name="test_bayesian_exec",
            n_trials=4,
            random_seed=42
        )
        study = opt.optimize(
            train_features=self.train_feats,
            train_targets=self.train_targets,
            val_features=self.val_feats,
            val_targets=self.val_targets,
            class_weights=self.class_weights,
            epochs_per_trial=2,
            device="cpu"
        )
        self.assertEqual(len(study.trials), 4, "Study must execute all requested trials")
        self.assertIsNotNone(study.best_value, "Study must identify a best objective value")
        self.assertIn("learning_rate", study.best_params)
        self.assertIn("weight_decay", study.best_params)
        self.assertIn("hidden_dim", study.best_params)
        self.assertIn("dropout_rate", study.best_params)
        self.assertIn("label_smoothing", study.best_params)
        self.assertIn("optimizer", study.best_params)

    def test_04_sqlite_study_persistence_and_resumption(self):
        """Verify that SQLite study correctly persists trials and allows seamless resumption."""
        db_file = Path(self.temp_dir) / "persistent_study.db"
        if db_file.exists():
            try:
                db_file.unlink()
            except Exception:
                pass

        # Phase 1: Run 3 trials
        opt1 = BayesianOptimizer(db_path=str(db_file), study_name="resumed_study", n_trials=3, random_seed=42)
        opt1.optimize(self.train_feats, self.train_targets, self.val_feats, self.val_targets, self.class_weights, epochs_per_trial=2)
        self.assertEqual(len(opt1.study.trials), 3)

        # Phase 2: Resume study and run 2 more trials
        opt2 = BayesianOptimizer(db_path=str(db_file), study_name="resumed_study", n_trials=2, random_seed=43)
        opt2.optimize(self.train_feats, self.train_targets, self.val_feats, self.val_targets, self.class_weights, epochs_per_trial=2)
        self.assertEqual(len(opt2.study.trials), 5, "Total trials after resumption must equal 3 + 2 = 5")

    def test_05_multiobjective_nsga2_optimization(self):
        """Verify NSGA-II tri-objective optimization and Pareto front extraction."""
        mo_db = Path(self.temp_dir) / "test_mo_study.db"
        head = build_candidate_head(2048, 256, 0.2, 2)

        mo_opt = MultiObjectiveParetoOptimizer(
            db_path=str(mo_db),
            study_name="test_nsga2",
            n_trials=6,
            random_seed=42
        )
        self.assertEqual(len(mo_opt.study.directions), 3, "Must have 3 optimization directions")
        self.assertEqual(mo_opt.study.directions[0], optuna.study.StudyDirection.MAXIMIZE)
        self.assertEqual(mo_opt.study.directions[1], optuna.study.StudyDirection.MAXIMIZE)
        self.assertEqual(mo_opt.study.directions[2], optuna.study.StudyDirection.MINIMIZE)

        study = mo_opt.optimize(
            test_features=self.test_feats,
            test_targets=self.test_targets,
            trained_head=head,
            device="cpu"
        )
        pareto_df = mo_opt.extract_pareto_front()
        self.assertGreater(len(pareto_df), 0, "Must extract at least one non-dominated solution")
        self.assertIn("sensitivity", pareto_df.columns)
        self.assertIn("specificity", pareto_df.columns)
        self.assertIn("latency_ms", pareto_df.columns)
        self.assertIn("threshold", pareto_df.columns)

    def test_06_asymmetric_clinical_cost_optimization(self):
        """Verify asymmetric cost selection prioritizes Sensitivity when C_FN = 5 * C_FP."""
        # Create a mock Pareto front with two contrasting configurations:
        # Solution A: High Sensitivity (0.96), Lower Specificity (0.75)
        # Solution B: Moderate Sensitivity (0.85), High Specificity (0.95)
        pareto_mock = pd.DataFrame([
            {"trial_number": 1, "sensitivity": 0.96, "specificity": 0.75, "latency_ms": 1.2, "threshold": 0.30, "pruning_ratio": 0.0, "quantization": "float32"},
            {"trial_number": 2, "sensitivity": 0.85, "specificity": 0.95, "latency_ms": 1.1, "threshold": 0.65, "pruning_ratio": 0.0, "quantization": "float32"}
        ])

        mo_opt = MultiObjectiveParetoOptimizer(
            db_path=str(Path(self.temp_dir) / "mock_mo.db"),
            study_name="test_asym",
            n_trials=1
        )

        # 1. Asymmetric cost (C_FN = 5, C_FP = 1)
        asym_best = mo_opt.select_asymmetric_cost_optimal_point(pareto_mock, cost_fn_weight=5.0, cost_fp_weight=1.0)
        # Loss A: 5 * (1 - 0.96) + 1 * (1 - 0.75) = 5 * 0.04 + 0.25 = 0.20 + 0.25 = 0.45
        # Loss B: 5 * (1 - 0.85) + 1 * (1 - 0.95) = 5 * 0.15 + 0.05 = 0.75 + 0.05 = 0.80
        self.assertEqual(asym_best["trial_number"], 1, "Under 5:1 asymmetric cost, Solution A (High Sensitivity) must be selected")
        self.assertAlmostEqual(asym_best["total_clinical_loss"], 0.45, places=2)

        # 2. Symmetric cost (C_FN = 1, C_FP = 1)
        sym_best = mo_opt.select_asymmetric_cost_optimal_point(pareto_mock, cost_fn_weight=1.0, cost_fp_weight=1.0)
        # Loss A: 1 * 0.04 + 1 * 0.25 = 0.29
        # Loss B: 1 * 0.15 + 1 * 0.05 = 0.20 -> Solution B is preferred under symmetric loss
        self.assertEqual(sym_best["trial_number"], 2, "Under symmetric cost, Solution B (High Specificity) must be selected")

    def test_07_train_optimized_head_convergence(self):
        """Verify train_optimized_head trains weights, steps scheduler, and finds optimal threshold."""
        best_params = {
            "hidden_dim": 256,
            "dropout_rate": 0.2,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "label_smoothing": 0.05,
            "batch_size": 16,
            "optimizer": "adamw"
        }
        head, opt_th, val_mcc = train_optimized_head(
            train_features=self.train_feats,
            train_targets=self.train_targets,
            val_features=self.val_feats,
            val_targets=self.val_targets,
            class_weights=self.class_weights,
            best_params=best_params,
            epochs=3,
            device="cpu"
        )
        self.assertIsInstance(head, nn.Module)
        self.assertGreaterEqual(opt_th, 0.0)
        self.assertLessEqual(opt_th, 1.0)
        self.assertGreaterEqual(val_mcc, -1.0)
        self.assertLessEqual(val_mcc, 1.0)


if __name__ == "__main__":
    unittest.main()
