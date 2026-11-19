"""
Quarantine Management and Forensic Evidence Archival.
Manages:
- Safe isolation of rejected/tampered frames in `data/quarantine/{incident_id}`.
- Immutable binary preservation of raw wire frames for auditability.
- Structured forensic JSON metadata generation.
- Security event logging to `logs/security_audit.log`.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import json
import time
import uuid
import cv2
import numpy as np


class QuarantineManager:
    """
    Forensic Quarantine and Security Incident Recorder.
    """
    def __init__(
        self,
        quarantine_dir: str = "data/quarantine",
        audit_log_path: str = "logs/security_audit.log"
    ):
        self.quarantine_dir = Path(quarantine_dir)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = Path(audit_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def quarantine_incident(
        self,
        attack_category: str,
        violation_reason: str,
        raw_frame_bytes: bytes,
        header: Optional[Dict[str, Any]] = None,
        client_address: Optional[str] = "127.0.0.1",
        tampered_image: Optional[np.ndarray] = None,
        tamper_heatmap: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Isolate suspicious transmission into quarantine directory and log security incident.
        """
        now = time.time()
        incident_id = f"SEC_INCIDENT_{int(now)}_{uuid.uuid4().hex[:8]}"
        incident_folder = self.quarantine_dir / incident_id
        incident_folder.mkdir(parents=True, exist_ok=True)

        # 1. Save raw frame as immutable forensic evidence
        raw_evidence_file = incident_folder / "raw_frame.bin"
        with open(raw_evidence_file, "wb") as f:
            f.write(raw_frame_bytes)

        # 2. Save forensic metadata JSON
        evidence_info = {
            "incident_id": incident_id,
            "timestamp_utc": now,
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "client_address": client_address,
            "attack_category": attack_category,
            "violation_reason": violation_reason,
            "raw_frame_size_bytes": len(raw_frame_bytes),
            "header": header or {},
            "evidence_path": str(incident_folder.resolve())
        }

        # 3. If tampered image and heatmap provided, persist visual evidence
        if tampered_image is not None:
            img_path = incident_folder / "tampered_radiograph.png"
            cv2.imwrite(str(img_path), tampered_image)
            evidence_info["tampered_image_file"] = img_path.name

        if tamper_heatmap is not None:
            hm_path = incident_folder / "tamper_heatmap.png"
            # Scale heatmap 0-1 to 0-255
            hm_uint8 = (np.clip(tamper_heatmap, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(str(hm_path), hm_uint8)
            evidence_info["tamper_heatmap_file"] = hm_path.name

        metadata_file = incident_folder / "incident_evidence.json"
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(evidence_info, f, indent=2)

        # 4. Append entry to security audit log
        log_line = (
            f"[{evidence_info['timestamp_iso']}] [SECURITY_QUARANTINE] "
            f"ID={incident_id} CLIENT={client_address} ATTACK={attack_category} "
            f"REASON=\"{violation_reason}\" EVIDENCE=\"{incident_folder}\"\n"
        )
        with open(self.audit_log_path, "a", encoding="utf-8") as f:
            f.write(log_line)

        return evidence_info
