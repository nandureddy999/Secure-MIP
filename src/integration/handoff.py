"""
Secure Hand-off Controller Connecting Computer Networks (CN) to Digital Image Processing (DIP).
Orchestrates:
1. Frame ingestion and protocol decoding.
2. State machine lifecycle progression:
   RECEIVED -> VERIFYING -> ACCEPTED -> SENT_TO_DIP -> PROCESSING -> COMPLETED
   (Or on failure: VERIFYING -> REJECTED -> QUARANTINED -> BLOCKED)
3. Cryptographic and watermark verification via TransmissionVerifier.
4. Forensic evidence isolation via QuarantineManager on security breach.
5. Automated radiograph hand-off to DIP preprocessing and ResNet50 pneumonia inference.
"""

from typing import Dict, Any, Tuple, Optional
import time
import uuid
import numpy as np

from src.cn.protocol.framing import decode_frame_from_bytes, FrameError
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.integration.state_machine import HandoffStateMachine, TransmissionState
from src.integration.model_registry import ModelRegistry
from src.dip.segmentation.model import LungSegmenter


class SecureDIPHandoffController:
    """
    Central Orchestration Controller coupling CN Security to DIP & COMA Inference.
    """
    def __init__(
        self,
        verifier: TransmissionVerifier,
        model_registry: Optional[ModelRegistry] = None,
        quarantine_manager: Optional[QuarantineManager] = None,
        enable_segmentation_telemetry: bool = False
    ):
        self.verifier = verifier
        self.model_registry = model_registry or ModelRegistry()
        self.quarantine_manager = quarantine_manager or QuarantineManager()
        self.enable_segmentation_telemetry = enable_segmentation_telemetry
        self.segmenter: Optional[LungSegmenter] = None

        if self.enable_segmentation_telemetry:
            self.segmenter = LungSegmenter(device="cpu", target_size=(256, 256))

    def process_network_transmission(
        self,
        raw_frame_bytes: bytes,
        client_address: str = "127.0.0.1",
        use_asymmetric_risk: bool = True
    ) -> Dict[str, Any]:
        """
        Execute full lifecycle hand-off from network wire bytes to clinical diagnosis.
        """
        transmission_id = f"TRANS_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        sm = HandoffStateMachine(transmission_id)

        # Step 1: Decode binary framing
        sm.transition_to(TransmissionState.VERIFYING, "Parsing MIP-SEC-v1.0 binary framing")
        try:
            frame, _ = decode_frame_from_bytes(raw_frame_bytes)
        except FrameError as e:
            sm.transition_to(TransmissionState.REJECTED, f"Framing protocol error: {e}")
            sm.transition_to(TransmissionState.QUARANTINED, "Isolating malformed wire frame to quarantine")
            sm.transition_to(TransmissionState.BLOCKED, "Halting hand-off due to protocol violation")

            incident = self.quarantine_manager.quarantine_incident(
                attack_category="framing_anomaly",
                violation_reason=str(e),
                raw_frame_bytes=raw_frame_bytes,
                client_address=client_address
            )
            return {
                "status": "BLOCKED",
                "transmission_id": transmission_id,
                "reason": str(e),
                "quarantine_incident_id": incident["incident_id"],
                "lifecycle": sm.get_summary()
            }

        # Step 2: Multi-stage Cryptographic & Steganographic Verification
        is_valid, attack_cat, reason, image_np, heatmap, header = self.verifier.verify_frame(frame)

        if not is_valid:
            # Security Failure Branch
            sm.transition_to(TransmissionState.REJECTED, f"Security verification failed: {reason}")
            sm.transition_to(TransmissionState.QUARANTINED, f"Archiving evidence for attack '{attack_cat}'")
            sm.transition_to(TransmissionState.BLOCKED, "Transmission blocked from clinical workstation")

            incident = self.quarantine_manager.quarantine_incident(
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
                "transmission_id": transmission_id,
                "attack_category": attack_cat,
                "violation_reason": reason,
                "quarantine_incident_id": incident["incident_id"],
                "evidence_path": incident["evidence_path"],
                "lifecycle": sm.get_summary()
            }

        # Step 3: Success Branch -> Hand-off to DIP
        sm.transition_to(TransmissionState.ACCEPTED, "Cryptographic signatures and fragile watermarks verified")
        sm.transition_to(TransmissionState.SENT_TO_DIP, "Authentic radiograph dispatched to DIP processing pipeline")
        sm.transition_to(TransmissionState.PROCESSING, "Executing Letterbox-CLAHE preprocessing and ResNet50 inference")

        # Step 4: DIP Preprocessing & ResNet50 Inference
        diagnosis_result = self.model_registry.predict_radiograph(
            image_np=image_np,
            use_asymmetric=use_asymmetric_risk,
            device="cpu"
        )

        # Optional U-Net Lung Segmentation Telemetry
        segmentation_info = None
        if self.segmenter and image_np is not None:
            try:
                seg_out = self.segmenter.predict(image_np)
                if isinstance(seg_out, dict):
                    prob_map = seg_out.get("raw_combined", list(seg_out.values())[0])
                else:
                    prob_map = seg_out
                lung_area = float(np.sum(prob_map > 0.5))
                segmentation_info = {
                    "unet_inferred": True,
                    "segmented_lung_pixel_area": int(lung_area),
                    "lung_coverage_ratio": round(lung_area / float(image_np.size), 4)
                }
            except Exception as e:
                segmentation_info = {"unet_inferred": False, "error": str(e)}

        sm.transition_to(TransmissionState.COMPLETED, "Inference and diagnosis finalized successfully")

        return {
            "status": "COMPLETED",
            "transmission_id": transmission_id,
            "security_audit": {
                "sender_id": header.get("sender_id", "unknown"),
                "sequence_number": header.get("sequence_number", 0),
                "timestamp_utc": header.get("timestamp_utc", 0.0),
                "watermark_verified": True,
                "watermark_psnr_db": header.get("watermark_psnr_db", None),
                "sha256_digest": header.get("payload_sha256", None)
            },
            "clinical_diagnosis": diagnosis_result,
            "segmentation_telemetry": segmentation_info,
            "radiograph_shape": list(image_np.shape),
            "lifecycle": sm.get_summary()
        }
