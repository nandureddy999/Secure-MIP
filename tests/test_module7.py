"""
Unit and Integration Test Suite for Module 7: DIP-CN Integration & Model Registry.
Tests:
1. HandoffStateMachine valid success lifecycle transitions (RECEIVED -> COMPLETED).
2. HandoffStateMachine valid quarantine lifecycle transitions (RECEIVED -> BLOCKED).
3. IllegalStateTransitionError enforcement on invalid transition attempts.
4. ModelRegistry checkpoint discovery, metadata extraction, and fallback prioritization.
5. ModelRegistry model loading, weight dtype conversion, and radiograph prediction.
6. SecureDIPHandoffController end-to-end processing of authentic medical transmissions.
7. SecureDIPHandoffController automatic interception, quarantine archival, and pipeline blocking.
"""

import unittest
from pathlib import Path
import time
import numpy as np
import torch

from src.integration.state_machine import (
    TransmissionState,
    IllegalStateTransitionError,
    HandoffStateMachine
)
from src.integration.model_registry import ModelRegistry
from src.integration.handoff import SecureDIPHandoffController
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.quarantine.quarantine_manager import QuarantineManager


class TestModule7Integration(unittest.TestCase):
    """Test suite for DIP-CN integration and model registry."""

    def setUp(self):
        """Set up test environment, keys, and synthetic radiograph."""
        self.sender_id = "INTEGRATION_TEST_NODE"
        self.signer = Ed25519Signer()
        self.aes_cipher = AESGCMCipher()
        self.watermark_key = b"INTEGRATION_WATERMARK_SECRET_KEY"
        self.trusted_keys = {self.sender_id: self.signer.public_bytes}

        self.verifier = TransmissionVerifier(
            trusted_public_keys=self.trusted_keys,
            aes_cipher=self.aes_cipher,
            watermark_key=self.watermark_key,
            max_time_skew_seconds=300.0
        )

        self.client = SecureTransmissionClient(
            sender_id=self.sender_id,
            signer=self.signer,
            aes_cipher=self.aes_cipher,
            watermark_key=self.watermark_key
        )

        self.model_registry = ModelRegistry(checkpoint_dir="checkpoints")
        self.quarantine_mgr = QuarantineManager(
            quarantine_dir="data/quarantine",
            audit_log_path="logs/security_audit.log"
        )

        # Synthetic 64x64 radiograph
        self.test_img = np.random.randint(50, 200, (64, 64), dtype=np.uint8)

    def test_01_state_machine_valid_success_path(self):
        """Verify the 6-stage authorized success transition path."""
        sm = HandoffStateMachine("TRANS_SUCCESS_001")
        self.assertEqual(sm.current_state, TransmissionState.RECEIVED)

        sm.transition_to(TransmissionState.VERIFYING)
        self.assertEqual(sm.current_state, TransmissionState.VERIFYING)

        sm.transition_to(TransmissionState.ACCEPTED)
        self.assertEqual(sm.current_state, TransmissionState.ACCEPTED)

        sm.transition_to(TransmissionState.SENT_TO_DIP)
        self.assertEqual(sm.current_state, TransmissionState.SENT_TO_DIP)

        sm.transition_to(TransmissionState.PROCESSING)
        self.assertEqual(sm.current_state, TransmissionState.PROCESSING)

        sm.transition_to(TransmissionState.COMPLETED)
        self.assertEqual(sm.current_state, TransmissionState.COMPLETED)
        self.assertTrue(sm.is_terminal())

        summary = sm.get_summary()
        self.assertEqual(summary["final_state"], "COMPLETED")
        self.assertEqual(summary["transition_count"], 6)

    def test_02_state_machine_valid_quarantine_path(self):
        """Verify the 5-stage authorized quarantine rejection path."""
        sm = HandoffStateMachine("TRANS_FAIL_001")
        sm.transition_to(TransmissionState.VERIFYING)
        sm.transition_to(TransmissionState.REJECTED)
        sm.transition_to(TransmissionState.QUARANTINED)
        sm.transition_to(TransmissionState.BLOCKED)
        self.assertEqual(sm.current_state, TransmissionState.BLOCKED)
        self.assertTrue(sm.is_terminal())

        summary = sm.get_summary()
        self.assertEqual(summary["final_state"], "BLOCKED")
        self.assertEqual(summary["transition_count"], 5)

    def test_03_state_machine_illegal_transition_rejection(self):
        """Verify that out-of-order or unauthorized transitions raise IllegalStateTransitionError."""
        sm = HandoffStateMachine("TRANS_ILLEGAL_001")

        # 1. Cannot skip directly from RECEIVED to COMPLETED
        with self.assertRaises(IllegalStateTransitionError):
            sm.transition_to(TransmissionState.COMPLETED)

        # 2. Cannot skip directly to PROCESSING
        with self.assertRaises(IllegalStateTransitionError):
            sm.transition_to(TransmissionState.PROCESSING)

        # 3. Transition to VERIFYING, then cannot jump to SENT_TO_DIP without ACCEPTED
        sm.transition_to(TransmissionState.VERIFYING)
        with self.assertRaises(IllegalStateTransitionError):
            sm.transition_to(TransmissionState.SENT_TO_DIP)

        # 4. Terminal state transition attempt
        sm.transition_to(TransmissionState.REJECTED)
        sm.transition_to(TransmissionState.QUARANTINED)
        sm.transition_to(TransmissionState.BLOCKED)
        with self.assertRaises(IllegalStateTransitionError):
            sm.transition_to(TransmissionState.COMPLETED)

    def test_04_model_registry_discovery_and_metadata(self):
        """Verify model discovery scans checkpoints and extracts valid metadata."""
        checkpoints = self.model_registry.list_available_checkpoints()
        self.assertGreater(len(checkpoints), 0, "Must discover at least one checkpoint in checkpoints/")

        filenames = [c["filename"] for c in checkpoints]
        self.assertTrue(
            any("best_model_exp_d_optimized.pt" in f or "best_classifier_registry.pt" in f for f in filenames),
            "Registered model or Exp D checkpoint must be discovered"
        )

    def test_05_model_registry_load_and_predict(self):
        """Verify loading top classifier and generating structured clinical predictions."""
        model, meta = self.model_registry.load_best_classifier(device="cpu")
        self.assertIsInstance(model, torch.nn.Module)
        self.assertIn("checkpoint_file", meta)
        self.assertIn("val_mcc", meta)

        # Predict on synthetic 2D radiograph
        pred = self.model_registry.predict_radiograph(
            image_np=self.test_img,
            model=model,
            metadata=meta,
            use_asymmetric=True,
            device="cpu"
        )
        self.assertIn(pred["prediction"], ["NORMAL", "PNEUMONIA"])
        self.assertGreaterEqual(pred["pneumonia_probability"], 0.0)
        self.assertLessEqual(pred["pneumonia_probability"], 1.0)
        self.assertIn(pred["clinical_risk"], ["HIGH_RISK", "MODERATE_RISK", "LOW_RISK"])
        self.assertEqual(pred["operating_mode"], "asymmetric_clinical_cost")

    def test_06_secure_dip_handoff_valid_transmission(self):
        """Verify end-to-end execution of authentic network transmission to clinical diagnosis."""
        controller = SecureDIPHandoffController(
            verifier=self.verifier,
            model_registry=self.model_registry,
            quarantine_manager=self.quarantine_mgr
        )

        _, raw_bytes, psnr = self.client.prepare_secured_frame(self.test_img)
        result = controller.process_network_transmission(raw_bytes, use_asymmetric_risk=True)

        self.assertEqual(result["status"], "COMPLETED")
        self.assertIn("transmission_id", result)
        self.assertTrue(result["security_audit"]["watermark_verified"])
        self.assertIn(result["clinical_diagnosis"]["prediction"], ["NORMAL", "PNEUMONIA"])
        self.assertEqual(result["lifecycle"]["final_state"], "COMPLETED")
        self.assertEqual(result["lifecycle"]["transition_count"], 6)

    def test_07_secure_dip_handoff_quarantine_breach(self):
        """Verify that tampered transmission is intercepted, quarantined, and blocked from DIP."""
        controller = SecureDIPHandoffController(
            verifier=self.verifier,
            model_registry=self.model_registry,
            quarantine_manager=self.quarantine_mgr
        )

        _, raw_bytes, _ = self.client.prepare_secured_frame(self.test_img)
        # Flip single bit in ciphertext
        tampered_bytes = bytearray(raw_bytes)
        tampered_bytes[-10] ^= 0x01

        result = controller.process_network_transmission(bytes(tampered_bytes))

        self.assertEqual(result["status"], "BLOCKED")
        self.assertIn("quarantine_incident_id", result)
        self.assertIn(result["attack_category"], ["ciphertext_tampering", "invalid_signature"])
        self.assertEqual(result["lifecycle"]["final_state"], "BLOCKED")
        self.assertEqual(result["lifecycle"]["transition_count"], 5)


if __name__ == "__main__":
    unittest.main()
