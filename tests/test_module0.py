"""
Test Suite for Module 0: Workspace Inspection & Architecture.
Verifies project structure, configuration validity, and environment contracts.
Compatible with standard library unittest and pytest.
"""

import os
import unittest
import yaml


class TestModule0(unittest.TestCase):
    def test_directory_structure(self):
        """Verify that all core directories and package scaffolds exist."""
        required_dirs = [
            "configs",
            "data/raw", "data/corrected", "data/manifests", "data/processed", "data/quarantine",
            "src/dataset",
            "src/dip/preprocessing", "src/dip/segmentation", "src/dip/visualization",
            "src/classification/models", "src/classification/training", "src/classification/evaluation",
            "src/coma/bayesian", "src/coma/multiobjective", "src/coma/evaluation",
            "src/cn/client", "src/cn/server", "src/cn/protocol", "src/cn/cryptography",
            "src/cn/watermark", "src/cn/verification", "src/cn/quarantine",
            "src/integration", "src/common",
            "experiments/dip", "experiments/segmentation", "experiments/classification",
            "experiments/coma", "experiments/cn",
            "outputs/dataset_audit", "outputs/preprocessing", "outputs/segmentation",
            "outputs/classification", "outputs/optimization", "outputs/security",
            "outputs/integration", "outputs/reports",
            "checkpoints", "logs", "tests", "notebooks",
            "app/gui", "app/cli"
        ]
        for d in required_dirs:
            norm_d = os.path.normpath(d)
            self.assertTrue(os.path.isdir(norm_d), f"Missing required directory: {d}")

    def test_package_init_files(self):
        """Verify Python package __init__.py files exist in code packages."""
        packages = [
            "src",
            "src/dataset",
            "src/dip", "src/dip/preprocessing", "src/dip/segmentation", "src/dip/visualization",
            "src/classification", "src/classification/models", "src/classification/training", "src/classification/evaluation",
            "src/coma", "src/coma/bayesian", "src/coma/multiobjective", "src/coma/evaluation",
            "src/cn", "src/cn/client", "src/cn/server", "src/cn/protocol", "src/cn/cryptography",
            "src/cn/watermark", "src/cn/verification", "src/cn/quarantine",
            "src/integration", "src/common",
            "app", "app/gui", "app/cli"
        ]
        for pkg in packages:
            init_file = os.path.join(os.path.normpath(pkg), "__init__.py")
            self.assertTrue(os.path.isfile(init_file), f"Missing __init__.py in package: {pkg}")

    def test_core_documentation_and_config_files(self):
        """Verify required top-level files exist and are not empty."""
        files = [
            "README.md",
            "MODULE_TRACKER.md",
            "PROJECT_ARCHITECTURE.md",
            "requirements.txt",
            ".gitignore",
            ".env.example"
        ]
        for f in files:
            self.assertTrue(os.path.isfile(f), f"Missing required root file: {f}")
            self.assertGreater(os.path.getsize(f), 0, f"File is empty: {f}")

    def test_yaml_configurations_syntax_and_schema(self):
        """Verify all YAML configurations load correctly and contain required top-level sections."""
        configs = {
            "configs/dataset.yaml": ["dataset"],
            "configs/preprocessing.yaml": ["preprocessing"],
            "configs/segmentation.yaml": ["segmentation"],
            "configs/classification.yaml": ["classification"],
            "configs/optimization.yaml": ["optimization"],
            "configs/security.yaml": ["security"]
        }
        for path, expected_keys in configs.items():
            self.assertTrue(os.path.isfile(path), f"Configuration file missing: {path}")
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self.assertIsInstance(data, dict), f"Config {path} did not parse as dictionary"
            for k in expected_keys:
                self.assertIn(k, data, f"Key '{k}' missing from {path}")

    def test_gitignore_rules(self):
        """Verify .gitignore blocks dataset paths, checkpoints, and secrets."""
        with open(".gitignore", "r", encoding="utf-8") as f:
            content = f.read()
        required_patterns = [
            "data/raw/*",
            "data/corrected/*",
            "checkpoints/*",
            "*.pt",
            "*.key",
            "*.pem",
            ".env"
        ]
        for pattern in required_patterns:
            self.assertIn(pattern, content, f"Pattern '{pattern}' missing from .gitignore")

    def test_installed_environment_capabilities(self):
        """Verify Python version and fundamental libraries are usable."""
        import torch
        import numpy as np
        import pandas as pd
        import optuna
        import cryptography

        self.assertIsNotNone(torch.__version__)
        self.assertIsNotNone(np.__version__)
        self.assertIsNotNone(pd.__version__)
        self.assertIsNotNone(optuna.__version__)
        self.assertIsNotNone(cryptography.__version__)


if __name__ == "__main__":
    unittest.main()
