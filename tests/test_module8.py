"""
Unit and Integration Test Suite for Module 8: Complete System Integration & Pipeline Benchmarking.
Tests:
1. End-to-end direct local radiograph processing (DIP -> U-Net -> ResNet50).
2. End-to-end secure transmission processing (Watermark -> AES-GCM -> Ed25519 -> Frame -> Decrypt -> Verify -> DIP -> UNet -> ResNet50).
3. Raw network wire frame processing and verification.
4. Security attack containment and quarantine isolation (tampered frame -> BLOCKED).
5. U-Net lung segmentation integration and anatomical telemetry.
6. Asymmetric clinical risk thresholding (tau* = 0.570).
7. Publication-grade 5-panel clinical diagnostic report generation.
8. Benchmarking harness execution and metric serialization.
"""

import unittest
from pathlib import Path
import tempfile
import shutil
import json
import numpy as np
import cv2

from src.pipeline import SecureMIPPipeline
from src.integration.benchmark import run_pipeline_benchmark
from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.integration.model_registry import ModelRegistry


class TestModule8Integration(unittest.TestCase):
    """Module 8 End-to-End System Integration Test Suite."""

    @classmethod
    def setUpClass(cls):
        """Create shared synthetic test radiograph and temporary testing sandbox."""
        cls.test_dir = Path("tests/.tmp_test_runs/module8")
        cls.test_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic 512x512 chest radiograph with realistic pulmonary density
        cls.synthetic_img = np.full((512, 512), 120, dtype=np.uint8)
        # Add rib and soft tissue gradients
        cv2.circle(cls.synthetic_img, (160, 250), 90, 45, -1)  # Right lung
        cv2.circle(cls.synthetic_img, (350, 250), 85, 45, -1)  # Left lung
        cv2.GaussianBlur(cls.synthetic_img, (15, 15), 0, dst=cls.synthetic_img)

        cls.synthetic_img_path = cls.test_dir / "sample_radiograph.png"
        cv2.imwrite(str(cls.synthetic_img_path), cls.synthetic_img)

        # Shared pipeline instance
        cls.pipeline = SecureMIPPipeline(
            quarantine_dir=str(cls.test_dir / "quarantine"),
            audit_log_path=str(cls.test_dir / "security_audit.log"),
            enable_unet=True,
            device="cpu"
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary test sandbox."""
        import matplotlib.pyplot as plt
        import gc
        plt.close("all")
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir, ignore_errors=True)
        gc.collect()

    def tearDown(self):
        import matplotlib.pyplot as plt
        import gc
        plt.close("all")
        gc.collect()

    def test_01_local_direct_image_execution(self):
        """Verify pipeline execution in local direct mode (bypassing CN transmission)."""
        res = self.pipeline.run_on_image(
            image_input=self.synthetic_img,
            secure_transmission=False,
            use_asymmetric_risk=True
        )

        self.assertEqual(res["status"], "COMPLETED")
        self.assertIn("LOCAL_", res["transmission_id"])
        self.assertIn("clinical_diagnosis", res)
        self.assertIn("prediction", res["clinical_diagnosis"])
        self.assertIn(res["clinical_diagnosis"]["prediction"], ["NORMAL", "PNEUMONIA"])
        self.assertEqual(res["clinical_diagnosis"]["decision_threshold"], 0.57)

        # DIP telemetry checks
        self.assertEqual(res["dip_telemetry"]["target_size"], [224, 224])
        # Latency breakdown checks
        timings = res["timing_breakdown"]
        self.assertGreater(timings["total_pipeline_latency_ms"], 0.0)
        self.assertGreater(timings["resnet50_inference_ms"], 0.0)

    def test_02_secure_transmission_image_execution(self):
        """Verify complete pipeline execution with fragile watermarking and CN security."""
        res = self.pipeline.run_on_image(
            image_input=self.synthetic_img,
            secure_transmission=True,
            use_asymmetric_risk=True
        )

        self.assertEqual(res["status"], "COMPLETED")
        self.assertIn("TRANS_", res["transmission_id"])
        # Watermark integrity
        sec = res["security_audit"]
        self.assertTrue(sec["watermark_verified"])
        self.assertGreaterEqual(sec["watermark_psnr_db"], 40.0)

        # Timings check
        timings = res["timing_breakdown"]
        self.assertIn("watermark_embed_ms", timings)
        self.assertIn("client_crypto_pack_ms", timings)
        self.assertIn("server_verify_decode_ms", timings)
        self.assertIn("unet_segmentation_ms", timings)
        self.assertIn("resnet50_inference_ms", timings)

    def test_03_wire_frame_processing(self):
        """Verify processing of pre-assembled MIP-SEC-v1.0 network frames."""
        frame, frame_bytes, _ = self.pipeline.client.prepare_secured_frame(
            self.synthetic_img,
            extra_metadata={"source_ref": "test_wire_frame"}
        )

        res = self.pipeline.run_on_wire_frame(frame_bytes)
        self.assertEqual(res["status"], "ACCEPTED")
        self.assertIsNotNone(res["verified_image"])
        self.assertEqual(res["verified_image"].shape, (512, 512))
        self.assertTrue(res["security_audit"]["watermark_verified"])

    def test_04_tampered_frame_quarantine_containment(self):
        """Verify malicious ciphertext modification is quarantined and blocked from DIP."""
        frame, frame_bytes, _ = self.pipeline.client.prepare_secured_frame(self.synthetic_img)

        # Tamper a single bit in the ciphertext payload
        tampered_bytes = bytearray(frame_bytes)
        tampered_bytes[-10] ^= 0xFF
        tampered_frame = bytes(tampered_bytes)

        res = self.pipeline.run_on_wire_frame(tampered_frame)
        self.assertEqual(res["status"], "BLOCKED")
        self.assertIn("quarantine_incident_id", res)
        self.assertIn(res["attack_category"], ["ciphertext_tampering", "invalid_signature"])

    def test_05_unet_segmentation_telemetry(self):
        """Verify U-Net produces valid anatomical lung contours and telemetry."""
        res = self.pipeline.run_on_image(
            image_input=self.synthetic_img,
            secure_transmission=False,
            use_asymmetric_risk=True
        )

        unet_info = res["segmentation_telemetry"]
        self.assertTrue(unet_info["unet_executed"])
        self.assertGreater(unet_info["segmented_lung_area_pixels"], 0)
        self.assertGreater(unet_info["lung_coverage_ratio"], 0.0)
        self.assertLess(unet_info["lung_coverage_ratio"], 1.0)
        self.assertGreater(unet_info["hemithorax_ratio"], 0.0)

    def test_06_asymmetric_clinical_risk_decision(self):
        """Verify clinical risk assignment and calibrated decision thresholding."""
        res_asym = self.pipeline.run_on_image(self.synthetic_img, use_asymmetric_risk=True)
        res_sym = self.pipeline.run_on_image(self.synthetic_img, use_asymmetric_risk=False)

        self.assertEqual(res_asym["clinical_diagnosis"]["decision_threshold"], 0.57)
        self.assertEqual(res_asym["clinical_diagnosis"]["operating_mode"], "asymmetric_clinical_cost")

        diag = res_asym["clinical_diagnosis"]
        self.assertIn(diag["clinical_risk"], ["HIGH_RISK", "MODERATE_RISK", "LOW_RISK"])
        self.assertAlmostEqual(diag["pneumonia_probability"] + diag["normal_probability"], 1.0, places=3)

    def test_07_clinical_report_generation(self):
        """Verify generation of the 5-panel clinical diagnostic report image and JSON."""
        res = self.pipeline.run_on_image(
            image_input=self.synthetic_img,
            secure_transmission=True,
            use_asymmetric_risk=True
        )

        out_img = self.test_dir / "test_report.png"
        out_json = self.test_dir / "test_report.json"

        img_path, json_path = self.pipeline.generate_clinical_report(res, out_img, out_json)

        self.assertTrue(img_path.exists())
        self.assertGreater(img_path.stat().st_size, 20_000)  # > 20 KB image
        self.assertTrue(json_path.exists())

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["status"], "COMPLETED")
        self.assertIn("clinical_diagnosis", data)
        self.assertIn("timing_breakdown", data)


if __name__ == "__main__":
    unittest.main()
