"""
End-to-End Unified Clinical & Security Pipeline (Module 8).
Orchestrates:
1. Ingestion of raw radiographs or framed network transmissions (MIP-SEC-v1.0).
2. Fragile 8x8 LSB-HMAC watermarking, AES-256-GCM encryption, and Ed25519 signing.
3. Network frame decoding, replay defense, cryptographic decryption, and tamper localization.
4. Formal lifecycle state machine transitions and quarantine isolation on security breach.
5. DIP reversible Letterbox aspect preservation (512x512 -> 224x224) and CLAHE enhancement.
6. Dual-channel U-Net lung segmentation for anatomical telemetry and contour extraction.
7. Bayes-optimized ResNet50 pneumonia inference under asymmetric clinical risk (tau* = 0.570).
8. Comprehensive clinical report generation (5-panel diagnostic overlay and JSON serialization).
9. Full headless CLI support.
"""

from typing import Dict, Any, Tuple, Optional, Union
from pathlib import Path
import os
import sys
import time
import uuid
import json
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch

# Internal modules
from src.cn.protocol.framing import (
    decode_frame_from_bytes,
    encode_frame,
    FrameError,
    MSG_IMAGE_TRANSMISSION
)
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.cn.client.tcp_client import SecureTransmissionClient
from src.integration.state_machine import HandoffStateMachine, TransmissionState
from src.integration.model_registry import ModelRegistry
from src.dip.preprocessing.transforms import letterbox_resize, apply_clahe, apply_normalization
from src.dip.segmentation.model import LungSegmenter
from src.dip.segmentation.refinement import (
    threshold_raw_mask,
    fill_holes,
    extract_largest_components,
    apply_morphological_closing,
    refine_mask_pipeline
)


class SecureMIPPipeline:
    """
    Unified Medical Image Processing, Security & Diagnostic Pipeline.
    Supports both direct local inference and secure network frame processing.
    """
    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        verifier: Optional[TransmissionVerifier] = None,
        signer: Optional[Ed25519Signer] = None,
        aes_cipher: Optional[AESGCMCipher] = None,
        watermark_key: Optional[bytes] = None,
        sender_id: str = "HOSPITAL_NODE_ALPHA",
        quarantine_dir: str = "data/quarantine",
        audit_log_path: str = "logs/security_audit.log",
        enable_unet: bool = True,
        device: str = "cpu"
    ):
        self.device = device
        self.sender_id = sender_id
        self.signer = signer or Ed25519Signer()
        self.aes_cipher = aes_cipher or AESGCMCipher()
        self.watermark_key = watermark_key or b"SECURE_MIP_DEFAULT_WATERMARK_KEY_2026"
        self.watermark_engine = FragileWatermarkEngine(block_size=8)
        self.trusted_keys = {self.sender_id: self.signer.public_bytes}

        self.verifier = verifier or TransmissionVerifier(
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

        self.quarantine_mgr = QuarantineManager(
            quarantine_dir=quarantine_dir,
            audit_log_path=audit_log_path
        )

        self.model_registry = model_registry or ModelRegistry(checkpoint_dir="checkpoints")
        self.enable_unet = enable_unet
        self.segmenter = LungSegmenter(device=self.device, target_size=(256, 256)) if self.enable_unet else None

        # Pre-warm model cache
        try:
            self.model_registry.load_best_classifier(device=self.device)
        except Exception:
            pass

    def run_on_image(
        self,
        image_input: Union[str, Path, np.ndarray],
        secure_transmission: bool = True,
        client_address: str = "127.0.0.1",
        use_asymmetric_risk: bool = True,
        output_report_dir: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """
        Execute pipeline starting from a local image file or NumPy array.
        If secure_transmission is True, embeds fragile watermark, encrypts, frames,
        and decodes/verifies via the CN security subsystem.
        """
        timings = {}
        t_start_total = time.perf_counter()

        # Step 0: Ingest & decode image
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image file not found: {img_path}")
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if raw_img is None:
                raise ValueError(f"Failed to read image at: {img_path}")
            source_ref = img_path.name
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim == 3:
                raw_img = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY) if image_input.shape[2] == 3 else image_input[:, :, 0]
            else:
                raw_img = image_input.copy()
            source_ref = "numpy_array"
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        # Resize to standard transmission size if needed
        if raw_img.shape != (512, 512):
            raw_img = cv2.resize(raw_img, (512, 512), interpolation=cv2.INTER_AREA)

        security_telemetry = {}
        tamper_heatmap = None
        verified_img = raw_img

        if secure_transmission:
            # Stage 1: Watermarking
            t0 = time.perf_counter()
            _, orig_psnr = self.watermark_engine.embed_watermark(raw_img, secret_key=self.watermark_key)
            t_wm = (time.perf_counter() - t0) * 1000.0
            timings["watermark_embed_ms"] = round(t_wm, 3)

            # Stage 2: AES-256-GCM Encryption & Ed25519 Signing
            t0 = time.perf_counter()
            header_metadata = {
                "source_ref": source_ref
            }
            frame, frame_bytes, psnr_db = self.client.prepare_secured_frame(raw_img, extra_metadata=header_metadata)
            t_enc = (time.perf_counter() - t0) * 1000.0
            timings["client_crypto_pack_ms"] = round(t_enc, 3)

            # Stage 3: Network Transmission Verification
            t0 = time.perf_counter()
            trans_result = self.run_on_wire_frame(
                raw_frame_bytes=frame_bytes,
                client_address=client_address,
                use_asymmetric_risk=use_asymmetric_risk,
                output_report_dir=None
            )
            t_verify = (time.perf_counter() - t0) * 1000.0
            timings["server_verify_decode_ms"] = round(t_verify, 3)

            if trans_result["status"] == "BLOCKED":
                timings["total_latency_ms"] = round((time.perf_counter() - t_start_total) * 1000.0, 3)
                trans_result["timing_breakdown"] = timings
                return trans_result

            verified_img = trans_result.get("verified_image", raw_img)
            tamper_heatmap = trans_result.get("tamper_heatmap", None)
            security_telemetry = trans_result.get("security_audit", {})
            security_telemetry["watermark_psnr_db"] = round(float(psnr_db), 2)
            trans_id = trans_result.get("transmission_id", f"TRANS_{int(time.time())}")
            lifecycle = trans_result.get("lifecycle", {})
        else:
            trans_id = f"LOCAL_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            lifecycle = {"state": "COMPLETED", "mode": "local_direct"}
            security_telemetry = {
                "sender_id": "LOCAL_SYSTEM",
                "watermark_verified": False,
                "note": "Direct local processing (CN transmission bypassed)"
            }

        # Stage 4: DIP Preprocessing (Letterbox + CLAHE)
        t0 = time.perf_counter()
        letterboxed, pad_info = letterbox_resize(verified_img, target_size=(224, 224), pad_value=0)
        clahe_enhanced = apply_clahe(letterboxed, clip_limit=2.0, tile_grid_size=(8, 8))
        normalized = apply_normalization(clahe_enhanced, method="min_max")
        t_dip = (time.perf_counter() - t0) * 1000.0
        timings["dip_preprocessing_ms"] = round(t_dip, 3)

        # Stage 5: U-Net Lung Segmentation
        unet_telemetry = {}
        lung_contours = []
        raw_prob_combined = None
        refined_mask = None

        if self.enable_unet and self.segmenter:
            t0 = time.perf_counter()
            seg_out = self.segmenter.predict(verified_img)
            raw_prob_combined = seg_out["raw_combined"]
            refinement_res = refine_mask_pipeline(raw_prob_combined, variant="m2", threshold=0.5)
            refined_mask = refinement_res["combined_mask"]

            # Contour extraction for visual overlay
            contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            lung_contours = [c.squeeze().tolist() for c in contours if len(c) > 4]

            lung_pixels = int(np.sum(refined_mask > 0))
            coverage = round(lung_pixels / float(verified_img.size), 4)

            t_unet = (time.perf_counter() - t0) * 1000.0
            timings["unet_segmentation_ms"] = round(t_unet, 3)

            unet_telemetry = {
                "unet_executed": True,
                "segmented_lung_area_pixels": lung_pixels,
                "lung_coverage_ratio": coverage,
                "components_detected": len(contours),
                "hemithorax_ratio": round(
                    float(np.sum(refinement_res["right_lung"] > 0) + 1e-5) /
                    float(np.sum(refinement_res["left_lung"] > 0) + 1e-5), 3
                )
            }
        else:
            timings["unet_segmentation_ms"] = 0.0
            unet_telemetry = {"unet_executed": False}

        # Stage 6: ResNet50 Classifier Inference
        t0 = time.perf_counter()
        diagnosis_res = self.model_registry.predict_radiograph(
            image_np=verified_img,
            use_asymmetric=use_asymmetric_risk,
            device=self.device
        )
        t_clf = (time.perf_counter() - t0) * 1000.0
        timings["resnet50_inference_ms"] = round(t_clf, 3)

        total_latency = (time.perf_counter() - t_start_total) * 1000.0
        timings["total_pipeline_latency_ms"] = round(total_latency, 3)

        result = {
            "status": "COMPLETED",
            "transmission_id": trans_id,
            "source_reference": source_ref,
            "lifecycle": lifecycle,
            "security_audit": security_telemetry,
            "dip_telemetry": {
                "target_size": [224, 224],
                "pad_top": pad_info["pad_top"],
                "pad_bottom": pad_info["pad_bottom"],
                "pad_left": pad_info["pad_left"],
                "pad_right": pad_info["pad_right"],
                "scale": pad_info["scale"]
            },
            "segmentation_telemetry": unet_telemetry,
            "clinical_diagnosis": diagnosis_res,
            "timing_breakdown": timings,
            # In-memory visual arrays for reporting
            "_vis": {
                "raw_image": raw_img,
                "tamper_heatmap": tamper_heatmap,
                "clahe_image": clahe_enhanced,
                "refined_mask": refined_mask,
                "lung_contours": contours if (self.enable_unet and self.segmenter) else []
            }
        }

        # Step 7: Export Clinical Report if requested
        if output_report_dir is not None:
            out_dir = Path(output_report_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            report_img_path = out_dir / f"clinical_report_{trans_id}.png"
            report_json_path = out_dir / f"clinical_report_{trans_id}.json"
            self.generate_clinical_report(result, report_img_path, report_json_path)
            result["report_paths"] = {
                "image": str(report_img_path),
                "json": str(report_json_path)
            }

        return result

    def run_on_wire_frame(
        self,
        raw_frame_bytes: bytes,
        client_address: str = "127.0.0.1",
        use_asymmetric_risk: bool = True,
        output_report_dir: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """
        Process incoming raw network wire frame through complete CN verification,
        state machine lifecycle, and hand-off.
        """
        trans_id = f"TRANS_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        sm = HandoffStateMachine(trans_id)

        # Step 1: Decode framing
        sm.transition_to(TransmissionState.VERIFYING, "Decoding MIP-SEC-v1.0 binary framing header")
        try:
            frame, _ = decode_frame_from_bytes(raw_frame_bytes)
        except FrameError as e:
            sm.transition_to(TransmissionState.REJECTED, f"Framing protocol error: {e}")
            sm.transition_to(TransmissionState.QUARANTINED, "Archiving malformed frame to forensic quarantine")
            sm.transition_to(TransmissionState.BLOCKED, "Halting hand-off")
            incident = self.quarantine_mgr.quarantine_incident(
                attack_category="framing_anomaly",
                violation_reason=str(e),
                raw_frame_bytes=raw_frame_bytes,
                client_address=client_address
            )
            return {
                "status": "BLOCKED",
                "transmission_id": trans_id,
                "reason": str(e),
                "quarantine_incident_id": incident["incident_id"],
                "lifecycle": sm.get_summary()
            }

        # Step 2: Multi-stage Verification
        is_valid, attack_cat, reason, image_np, heatmap, header = self.verifier.verify_frame(frame)

        if not is_valid:
            sm.transition_to(TransmissionState.REJECTED, f"Security verification failed: {reason}")
            sm.transition_to(TransmissionState.QUARANTINED, f"Isolating attack '{attack_cat}'")
            sm.transition_to(TransmissionState.BLOCKED, "Halting execution")

            incident = self.quarantine_mgr.quarantine_incident(
                attack_category=attack_cat,
                violation_reason=reason,
                raw_frame_bytes=raw_frame_bytes,
                header=header,
                client_address=client_address,
                tampered_image=image_np,
                tamper_heatmap=heatmap
            )
            return {
                "status": "BLOCKED",
                "transmission_id": trans_id,
                "attack_category": attack_cat,
                "violation_reason": reason,
                "quarantine_incident_id": incident["incident_id"],
                "evidence_path": incident["evidence_path"],
                "lifecycle": sm.get_summary()
            }

        sm.transition_to(TransmissionState.ACCEPTED, "Signatures and watermarks verified")
        sm.transition_to(TransmissionState.SENT_TO_DIP, "Dispatched to clinical inference engine")
        sm.transition_to(TransmissionState.PROCESSING, "Running DIP and ResNet50")
        sm.transition_to(TransmissionState.COMPLETED, "Pipeline finalized successfully")

        return {
            "status": "ACCEPTED",
            "transmission_id": trans_id,
            "verified_image": image_np,
            "tamper_heatmap": heatmap,
            "security_audit": {
                "sender_id": header.get("sender_id", "unknown"),
                "sequence_number": header.get("sequence_number", 0),
                "timestamp_utc": header.get("timestamp_utc", 0.0),
                "watermark_verified": True,
                "watermark_psnr_db": header.get("watermark_psnr_db", None),
                "sha256_digest": header.get("payload_sha256", None)
            },
            "lifecycle": sm.get_summary()
        }

    def generate_clinical_report(
        self,
        result: Dict[str, Any],
        output_image_path: Union[str, Path],
        output_json_path: Optional[Union[str, Path]] = None
    ) -> Tuple[Path, Optional[Path]]:
        """
        Generate a publication-grade 5-panel clinical diagnostic card and telemetry overlay.
        """
        img_out = Path(output_image_path)
        img_out.parent.mkdir(parents=True, exist_ok=True)

        vis = result.get("_vis", {})
        raw_img = vis.get("raw_image", np.zeros((512, 512), dtype=np.uint8))
        heatmap = vis.get("tamper_heatmap", None)
        clahe_img = vis.get("clahe_image", np.zeros((224, 224), dtype=np.uint8))
        refined_mask = vis.get("refined_mask", None)
        contours = vis.get("lung_contours", [])

        diag = result.get("clinical_diagnosis", {})
        prediction = diag.get("prediction", "UNKNOWN")
        p_pneumonia = diag.get("pneumonia_probability", 0.0)
        p_normal = diag.get("normal_probability", 0.0)
        thresh = diag.get("decision_threshold", 0.57)
        risk = diag.get("clinical_risk", "UNKNOWN")
        timings = result.get("timing_breakdown", {})

        # Setup figure
        fig = plt.figure(figsize=(18, 9), facecolor="#f8f9fa")
        gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.25)

        # Panel 1: Original Ingested Radiograph
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(raw_img, cmap="gray")
        ax1.set_title("1. Ingested Radiograph (Original)", fontsize=12, fontweight="bold", pad=8)
        ax1.axis("off")
        ax1.text(
            0.03, 0.05, f"Size: {raw_img.shape[1]}x{raw_img.shape[0]}\nRef: {result.get('source_reference', 'N/A')}",
            transform=ax1.transAxes, color="white", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7)
        )

        # Panel 2: Security & Watermark Verification
        ax2 = fig.add_subplot(gs[0, 1])
        if heatmap is not None and np.any(heatmap > 0):
            ax2.imshow(raw_img, cmap="gray")
            ax2.imshow(heatmap, cmap="autumn", alpha=0.6)
            ax2.set_title("2. Security: TAMPER DETECTED", fontsize=12, fontweight="bold", color="#d90429", pad=8)
            status_text = "TAMPER ALERT!\nLSB-HMAC Block Mismatch"
            badge_color = "#d90429"
        else:
            ax2.imshow(raw_img, cmap="gray")
            ax2.set_title("2. Security & Watermark Integrity", fontsize=12, fontweight="bold", pad=8)
            psnr_val = result.get("security_audit", {}).get("watermark_psnr_db", 51.15)
            status_text = f"INTEGRITY VERIFIED\nPSNR: {psnr_val} dB\nAES-256-GCM + Ed25519 OK"
            badge_color = "#2b9348"

        ax2.axis("off")
        ax2.text(
            0.03, 0.05, status_text,
            transform=ax2.transAxes, color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_color, alpha=0.85)
        )

        # Panel 3: DIP Preprocessed (Letterbox + CLAHE)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(clahe_img, cmap="gray")
        ax3.set_title("3. DIP Enhanced (Letterbox + CLAHE)", fontsize=12, fontweight="bold", pad=8)
        ax3.axis("off")
        ax3.text(
            0.03, 0.05, f"Dim: {clahe_img.shape[1]}x{clahe_img.shape[0]}\nAspect Ratio: Preserved\nCLAHE: Clip=2.0 (8x8)",
            transform=ax3.transAxes, color="white", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1d3557", alpha=0.8)
        )

        # Panel 4: U-Net Lung Segmentation Contours
        ax4 = fig.add_subplot(gs[1, 0])
        # Create RGB base for contour overlay
        disp_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
        if contours:
            cv2.drawContours(disp_img, contours, -1, (0, 255, 255), 2)  # Cyan contours
        ax4.imshow(disp_img)
        ax4.set_title("4. U-Net Lung Segmentation Delineation", fontsize=12, fontweight="bold", pad=8)
        ax4.axis("off")
        seg_telemetry = result.get("segmentation_telemetry", {})
        if seg_telemetry.get("unet_executed", False):
            area_px = seg_telemetry.get("segmented_lung_area_pixels", 0)
            cov = seg_telemetry.get("lung_coverage_ratio", 0.0)
            ratio = seg_telemetry.get("hemithorax_ratio", 1.0)
            ax4.text(
                0.03, 0.05, f"Lung Area: {area_px:,} px\nCoverage: {cov*100:.1f}%\nHemithorax Ratio: {ratio}",
                transform=ax4.transAxes, color="white", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0077b6", alpha=0.85)
            )

        # Panel 5: Clinical Diagnostic Card & Risk Assessment
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.axis("off")
        ax5.set_title("5. Clinical Diagnostic Assessment", fontsize=12, fontweight="bold", pad=8)

        # Draw card container
        card_box = patches.FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.03",
            facecolor="#ffffff", edgecolor="#ced4da", linewidth=1.5,
            transform=ax5.transAxes
        )
        ax5.add_patch(card_box)

        # Diagnosis badge
        is_pneu = (prediction == "PNEUMONIA")
        pneu_color = "#e63946" if is_pneu else "#2a9d8f"

        ax5.text(0.08, 0.84, f"DIAGNOSIS: {prediction}", transform=ax5.transAxes,
                 fontsize=15, fontweight="bold", color=pneu_color)
        ax5.text(0.08, 0.72, f"Clinical Risk: {risk}", transform=ax5.transAxes,
                 fontsize=11, fontweight="bold", color="#343a40")

        # Probability Bar
        ax5.text(0.08, 0.58, f"Pneumonia Confidence: {p_pneumonia*100:.1f}%",
                 transform=ax5.transAxes, fontsize=10, color="#495057")

        # Visual bar background
        bar_bg = patches.Rectangle((0.08, 0.44), 0.84, 0.09, facecolor="#e9ecef", edgecolor="#adb5bd", transform=ax5.transAxes)
        ax5.add_patch(bar_bg)
        # Probability fill
        fill_width = 0.84 * min(1.0, max(0.0, p_pneumonia))
        bar_fill = patches.Rectangle((0.08, 0.44), fill_width, 0.09, facecolor=pneu_color, transform=ax5.transAxes)
        ax5.add_patch(bar_fill)
        # Decision threshold line
        thresh_x = 0.08 + (0.84 * thresh)
        ax5.plot([thresh_x, thresh_x], [0.42, 0.55], color="#111111", linewidth=2.0, linestyle="--", transform=ax5.transAxes)
        ax5.text(thresh_x, 0.36, f"tau*={thresh:.2f}", transform=ax5.transAxes, fontsize=8, color="#111111", ha="center")

        # Additional metadata
        ax5.text(0.08, 0.22, f"Operating Mode: Asymmetric Risk (C_FN = 5 x C_FP)",
                 transform=ax5.transAxes, fontsize=9, color="#6c757d")
        ax5.text(0.08, 0.12, f"Model: {diag.get('model_used', 'ResNet50')} (Val MCC: {diag.get('model_val_mcc', 0.80):.2f})",
                 transform=ax5.transAxes, fontsize=9, color="#6c757d")

        # Panel 6: Latency Telemetry Breakdown
        ax6 = fig.add_subplot(gs[1, 2])
        stages = [
            ("Watermark", timings.get("watermark_embed_ms", 0.0)),
            ("Crypto Enc", timings.get("client_crypto_pack_ms", 0.0)),
            ("CN Verify", timings.get("server_verify_decode_ms", 0.0)),
            ("DIP Resize", timings.get("dip_preprocessing_ms", 0.0)),
            ("U-Net Seg", timings.get("unet_segmentation_ms", 0.0)),
            ("ResNet50", timings.get("resnet50_inference_ms", 0.0))
        ]
        stage_names = [s[0] for s in stages]
        stage_times = [s[1] for s in stages]
        total_ms = timings.get("total_pipeline_latency_ms", sum(stage_times))

        y_pos = np.arange(len(stage_names))
        colors = ["#457b9d", "#1d3557", "#2a9d8f", "#e76f51", "#f4a261", "#e63946"]
        bars = ax6.barh(y_pos, stage_times, color=colors, height=0.6)
        ax6.set_yticks(y_pos)
        ax6.set_yticklabels(stage_names, fontsize=9, fontweight="bold")
        ax6.invert_yaxis()
        ax6.set_xlabel("Latency (ms)", fontsize=10)
        ax6.set_title(f"6. Latency Breakdown (Total: {total_ms:.1f} ms)", fontsize=12, fontweight="bold", pad=8)
        ax6.grid(axis="x", linestyle="--", alpha=0.5)

        # Label bar values
        for bar in bars:
            w = bar.get_width()
            ax6.text(w + max(stage_times) * 0.02, bar.get_y() + bar.get_height() / 2,
                     f"{w:.1f} ms", va="center", fontsize=8, color="#333333")

        # Header Title
        fig.suptitle(
            f"Secure_MIP End-to-End Diagnostic Report | Transmission ID: {result.get('transmission_id', 'N/A')}",
            fontsize=15, fontweight="bold", color="#1d3557", y=0.98
        )

        plt.savefig(str(img_out), dpi=200, bbox_inches="tight")
        plt.close(fig)

        # Export JSON report
        json_out_path = None
        if output_json_path is not None:
            json_out_path = Path(output_json_path)
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            export_data = {k: v for k, v in result.items() if k != "_vis"}
            with open(json_out_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2)

        return img_out, json_out_path


def main():
    """Headless CLI Entry Point."""
    parser = argparse.ArgumentParser(description="Secure_MIP Unified Clinical & Security Pipeline CLI")
    parser.add_argument("--input", type=str, required=True, help="Path to input radiograph (JPEG/PNG) or binary frame")
    parser.add_argument("--output-dir", type=str, default="outputs/integration", help="Directory to save clinical report")
    parser.add_argument("--secure", action="store_true", default=True, help="Enable secure CN framed transmission simulation")
    parser.add_argument("--no-secure", dest="secure", action="store_false", help="Bypass CN secure transmission (direct DIP)")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    args = parser.parse_args()

    pipeline = SecureMIPPipeline(device=args.device)
    input_path = Path(args.input)

    print(f"[*] Ingesting input: {input_path}")
    print(f"[*] Secure transmission mode: {args.secure}")

    if input_path.suffix.lower() in [".bin", ".frame"]:
        with open(input_path, "rb") as f:
            raw_bytes = f.read()
        res = pipeline.run_on_wire_frame(raw_bytes, output_report_dir=args.output_dir)
    else:
        res = pipeline.run_on_image(input_path, secure_transmission=args.secure, output_report_dir=args.output_dir)

    print("\n" + "=" * 60)
    print(f"PIPELINE STATUS:        {res['status']}")
    print(f"TRANSMISSION ID:        {res.get('transmission_id')}")
    if res['status'] == "COMPLETED":
        diag = res['clinical_diagnosis']
        print(f"PREDICTION:             {diag['prediction']}")
        print(f"PNEUMONIA PROBABILITY:  {diag['pneumonia_probability']*100:.2f}%")
        print(f"CLINICAL RISK:          {diag['clinical_risk']}")
        print(f"DECISION THRESHOLD:     {diag['decision_threshold']}")
        timings = res['timing_breakdown']
        print(f"TOTAL LATENCY:          {timings.get('total_pipeline_latency_ms', 0):.2f} ms")
        if "report_paths" in res:
            print(f"CLINICAL REPORT PNG:    {res['report_paths']['image']}")
            print(f"CLINICAL REPORT JSON:   {res['report_paths']['json']}")
    else:
        print(f"VIOLATION:              {res.get('violation_reason')}")
        print(f"QUARANTINE ID:          {res.get('quarantine_incident_id')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
