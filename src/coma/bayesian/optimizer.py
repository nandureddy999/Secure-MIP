"""
Bayesian Hyperparameter Optimization Module using Optuna.
Optimizes ResNet50 pneumonia classification pipeline targeting Validation MCC.
Features:
- Tree-structured Parzen Estimator (TPE) sampling.
- MedianPruner for early stopping of underperforming trials.
- SQLite study persistence for seamless resumption.
- Multi-dimensional search space (learning rate, weight decay, dropout, label smoothing, optimizer, hidden dim).
"""

from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path
import json
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from src.classification.evaluation.metrics import compute_classification_metrics, find_optimal_threshold

# Suppress verbose Optuna logging during search
optuna.logging.set_verbosity(optuna.logging.WARNING)


class BayesianOptimizer:
    """
    Optuna-based Bayesian Hyperparameter Optimizer.
    """
    def __init__(
        self,
        db_path: str = "outputs/optimization/coma_bayesian_study.db",
        study_name: str = "pneumonia_bayesian_mcc",
        n_trials: int = 30,
        random_seed: int = 42
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_url = f"sqlite:///{self.db_path.as_posix()}"
        self.study_name = study_name
        self.n_trials = n_trials
        self.random_seed = random_seed

        self.sampler = TPESampler(seed=random_seed, multivariate=True)
        self.pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3, interval_steps=1)

        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_url,
            sampler=self.sampler,
            pruner=self.pruner,
            direction="maximize",
            load_if_exists=True
        )

    def optimize(
        self,
        train_features: torch.Tensor,
        train_targets: torch.Tensor,
        val_features: torch.Tensor,
        val_targets: torch.Tensor,
        class_weights: torch.Tensor,
        epochs_per_trial: int = 8,
        device: str = "cpu"
    ) -> optuna.Study:
        """
        Run Bayesian optimization trials over latent feature representations.
        """
        print(f"\n[COMA] Starting Bayesian Optimization ({self.n_trials} trials, target='val_mcc')...", flush=True)
        print(f"       Storage: {self.storage_url}", flush=True)

        y_val_np = val_targets.numpy()
        dev = torch.device(device)
        weights = class_weights.to(dev)

        def objective(trial: optuna.Trial) -> float:
            # 1. Sample hyperparameters
            lr = trial.suggest_float("learning_rate", 1e-4, 5e-2, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
            hidden_dim = trial.suggest_categorical("hidden_dim", [256, 512, 1024])
            dropout = trial.suggest_float("dropout_rate", 0.10, 0.50, step=0.05)
            label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.14, step=0.02)
            optimizer_name = trial.suggest_categorical("optimizer", ["adamw", "adam", "sgd_momentum"])
            batch_size = trial.suggest_categorical("batch_size", [16, 32])

            # 2. Build candidate classification head
            head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(2048, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout * 0.67),
                nn.Linear(hidden_dim, 2)
            ).to(dev)

            # 3. Configure optimizer
            if optimizer_name == "adamw":
                optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
            elif optimizer_name == "adam":
                optimizer = optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
            else:
                optimizer = optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

            criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

            train_ds = TensorDataset(train_features, train_targets)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

            best_trial_mcc = -1.0

            for epoch in range(1, epochs_per_trial + 1):
                head.train()
                for x_b, y_b in train_loader:
                    x_b = x_b.to(dev)
                    y_b = y_b.to(dev)
                    optimizer.zero_grad()
                    logits = head(x_b)
                    loss = criterion(logits, y_b)
                    loss.backward()
                    optimizer.step()

                # Evaluate Validation MCC
                head.eval()
                with torch.no_grad():
                    val_logits = head(val_features.to(dev))
                    val_probs = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()
                    _, val_mcc = find_optimal_threshold(y_val_np, val_probs, target_metric="mcc")

                if val_mcc > best_trial_mcc:
                    best_trial_mcc = val_mcc

                # Report intermediate score for pruning
                trial.report(val_mcc, step=epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            return float(best_trial_mcc)

        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        print(f"[COMA] Bayesian Optimization complete! Best Val MCC: {self.study.best_value:.4f}", flush=True)
        print(f"       Best Parameters: {self.study.best_params}", flush=True)
        return self.study
