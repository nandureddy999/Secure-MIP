"""
Central Hospital AI Tele-Radiology Workstation Web Server.
Port 8000: Web Dashboard (Mediora AI Healthcare UI)
Port 9999: Inbound TCP socket listener for MIP-SEC-v1.0 frames.
"""

import sys
import os
import time
import json
import threading
from typing import Dict, Any, List, Optional
from pathlib import Path

# Add project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.cn.server.tcp_server import SecureTransmissionServer
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.integration.saud_best_classifier import SaudBestClassifier
from src.cn.web_helpers import (
    get_local_ip,
    cv2_to_base64_png,
    make_tamper_overlay,
    load_and_preprocess_image,
    get_sample_catalog
)

# Global State Container
class HospitalState:
    def __init__(self):
        self.lock = threading.Lock()
        self.local_ip = get_local_ip()
        self.tcp_port = 9999
        self.http_port = 8000
        self.latest_event: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.stats = {
            "total_connections": 0,
            "valid_accepted": 0,
            "quarantined_rejected": 0
        }

state = HospitalState()

# Singleton Classifier
_classifier_instance = None
def get_classifier():
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = SaudBestClassifier()
    return _classifier_instance


def process_valid_image(image_np: np.ndarray, header: Dict[str, Any]) -> Dict[str, Any]:
    """Execute AI inference and package the event."""
    patient_id = header.get("patient_id", "PT-PEDI-UNKNOWN")
    sender_id = header.get("sender_id", "CLINIC_RURAL_01")
    seq_num = header.get("sequence_number", 0)

    # Convert raw image to base64
    raw_b64 = cv2_to_base64_png(image_np)

    # Run Saud 3 Champion Classifier
    try:
        clf = get_classifier()
        res = clf.predict(image_np)
        segmented_b64 = cv2_to_base64_png(res.get("soft_segmented_image"))
        diagnosis_data = {
            "prediction": res.get("prediction", "UNKNOWN"),
            "is_pneumonia": bool(res.get("is_pneumonia", False)),
            "confidence_percent": float(res.get("confidence_percent", 0.0)),
            "pneumonia_probability": float(res.get("pneumonia_probability", 0.0)),
            "operating_threshold": float(res.get("operating_threshold", 0.100)),
            "clinical_risk": res.get("clinical_risk", "UNKNOWN"),
            "timings_ms": res.get("timings_ms", {})
        }
    except Exception as e:
        segmented_b64 = raw_b64
        diagnosis_data = {
            "prediction": "AI_INFERENCE_ERROR",
            "is_pneumonia": False,
            "confidence_percent": 0.0,
            "pneumonia_probability": 0.0,
            "operating_threshold": 0.100,
            "clinical_risk": "MANUAL_REVIEW_REQUIRED",
            "error": str(e)
        }

    event = {
        "status": "ACCEPTED",
        "is_tampered": False,
        "patient_id": patient_id,
        "sender_id": sender_id,
        "sequence_number": seq_num,
        "timestamp_str": time.strftime("%H:%M:%S", time.gmtime()),
        "image_base64": raw_b64,
        "soft_segmented_base64": segmented_b64,
        "tamper_overlay_base64": "",
        "diagnosis": diagnosis_data,
        "violation_reason": "Verified Authentic (Ed25519 Valid, AES-GCM Valid, Watermark 100% Intact)"
    }
    return event


def on_valid_image_callback(image_np: np.ndarray, header: Dict[str, Any]):
    """Server callback when an authentic radiograph is verified over TCP."""
    event = process_valid_image(image_np, header)
    with state.lock:
        state.latest_event = event
        state.history.insert(0, {
            "timestamp_str": event["timestamp_str"],
            "patient_id": event["patient_id"],
            "sender_id": event["sender_id"],
            "status": "ACCEPTED",
            "attack_category": "None (Authentic)",
            "violation_reason": "Verified Authentic"
        })
        state.stats["total_connections"] += 1
        state.stats["valid_accepted"] += 1


def on_quarantine_callback(incident_info: Dict[str, Any], tampered_image: Optional[np.ndarray], tamper_heatmap: Optional[np.ndarray]):
    """Server callback when an adversarial attack or tampering is intercepted."""
    attack_cat = incident_info.get("attack_category", "unknown")
    reason = incident_info.get("violation_reason", "Security violation")
    incident_id = incident_info.get("incident_id", "N/A")
    hdr = incident_info.get("header") or {}
    patient_id = hdr.get("patient_id", "MALICIOUS_FRAME")
    sender_id = hdr.get("sender_id", "UNKNOWN_SENDER")

    raw_b64 = cv2_to_base64_png(tampered_image) if tampered_image is not None else ""
    tamper_overlay_b64 = ""
    if tampered_image is not None and tamper_heatmap is not None:
        overlay = make_tamper_overlay(tampered_image, tamper_heatmap)
        tamper_overlay_b64 = cv2_to_base64_png(overlay)

    event = {
        "status": "QUARANTINED",
        "is_tampered": True,
        "patient_id": patient_id,
        "sender_id": sender_id,
        "incident_id": incident_id,
        "attack_category": attack_cat,
        "violation_reason": reason,
        "timestamp_str": time.strftime("%H:%M:%S", time.gmtime()),
        "image_base64": raw_b64,
        "soft_segmented_base64": "",
        "tamper_overlay_base64": tamper_overlay_b64,
        "diagnosis": None
    }

    with state.lock:
        state.latest_event = event
        state.history.insert(0, {
            "timestamp_str": event["timestamp_str"],
            "patient_id": patient_id,
            "sender_id": sender_id,
            "status": "QUARANTINED",
            "attack_category": attack_cat,
            "violation_reason": reason
        })
        state.stats["total_connections"] += 1
        state.stats["quarantined_rejected"] += 1


# --- HTTP Handlers ---
async def handle_index(request):
    template_path = Path("app/templates/hospital_receiver.html")
    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(html_content)


async def handle_status(request):
    with state.lock:
        data = {
            "status": "ONLINE",
            "tcp_port": state.tcp_port,
            "http_port": state.http_port,
            "local_ip": state.local_ip,
            "total_connections": state.stats["total_connections"],
            "valid_accepted": state.stats["valid_accepted"],
            "quarantined_rejected": state.stats["quarantined_rejected"]
        }
    return JSONResponse(data)


async def handle_latest(request):
    with state.lock:
        return JSONResponse({"event": state.latest_event, "stats": state.stats})


async def handle_history(request):
    with state.lock:
        return JSONResponse({"history": state.history[:50]})


async def handle_diagnose_sample(request):
    """Demo simulator trigger from UI."""
    sample_type = request.query_params.get("sample_type", "pneumonia")
    samples = get_sample_catalog()
    chosen = None
    for s in samples:
        if sample_type.upper() in s["type"].upper():
            chosen = s
            break
    if not chosen and samples:
        chosen = samples[0]

    img = load_and_preprocess_image(chosen["file_path"], 512)
    header = {
        "patient_id": chosen["patient_id"],
        "sender_id": "SIMULATED_CLINIC_NODE",
        "sequence_number": 999
    }
    event = process_valid_image(img, header)

    with state.lock:
        state.latest_event = event
        state.history.insert(0, {
            "timestamp_str": event["timestamp_str"],
            "patient_id": event["patient_id"],
            "sender_id": event["sender_id"],
            "status": "ACCEPTED",
            "attack_category": "None (Simulated)",
            "violation_reason": "Verified Authentic"
        })
        state.stats["total_connections"] += 1
        state.stats["valid_accepted"] += 1

    return JSONResponse({"event": event})


routes = [
    Route("/", handle_index, methods=["GET"]),
    Route("/api/status", handle_status, methods=["GET"]),
    Route("/api/latest", handle_latest, methods=["GET"]),
    Route("/api/history", handle_history, methods=["GET"]),
    Route("/api/diagnose_sample", handle_diagnose_sample, methods=["POST", "GET"])
]

app = Starlette(routes=routes)


def start_tcp_server(host="0.0.0.0", port=9999):
    """Start background TCP listener for MIP-SEC-v1.0 frames."""
    clinic_seed = b"CLINIC_RURAL_01_ED25519_KEY_32B!"
    clinic_signer = Ed25519Signer(ed25519.Ed25519PrivateKey.from_private_bytes(clinic_seed))
    
    aes_key = b"SECURE_MIP_DIAGNOSTIC_KEY_32BYTE"[:32]
    cipher = AESGCMCipher(aes_key)
    watermark_key = b"HOSPITAL_SECRET_WATERMARK_KEY_32"[:32]

    trusted_keys = {
        "CLINIC_RURAL_01": clinic_signer.public_bytes,
        "MOBILE_DIAGNOSTIC_VAN_04": clinic_signer.public_bytes
    }
    verifier = TransmissionVerifier(
        trusted_public_keys=trusted_keys,
        aes_cipher=cipher,
        watermark_key=watermark_key
    )
    quarantine_manager = QuarantineManager(quarantine_dir="outputs/security/live_server_quarantine")

    server = SecureTransmissionServer(
        host=host,
        port=port,
        verifier=verifier,
        quarantine_manager=quarantine_manager,
        on_valid_image_callback=on_valid_image_callback,
        on_quarantine_callback=on_quarantine_callback
    )
    server.start()
    return server


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Mediora Central Hospital AI Server")
    parser.add_argument("--http-port", type=int, default=8000, help="Web UI port (default: 8000)")
    parser.add_argument("--tcp-port", type=int, default=9999, help="TCP socket port (default: 9999)")
    args = parser.parse_args()

    state.tcp_port = args.tcp_port
    state.http_port = args.http_port

    print("="*75)
    print("  MEDIORA AI HEALTHCARE WORKSTATION: CENTRAL HOSPITAL SERVER NODE")
    print("="*75)
    print(f" • Web Dashboard URL: http://0.0.0.0:{args.http_port} (or http://{state.local_ip}:{args.http_port})")
    print(f" • TCP Socket Port  : {args.tcp_port}")
    print(f" • Local Network IP : {state.local_ip}  <-- Enter this IP in the Sender UI!")
    print(f" • Cryptography     : AES-256-GCM + Ed25519 + 8x8 Fragile LSB-HMAC")
    print(f" • AI Diagnostics   : Saud 3 Champion ResNet-50 (tau* = 0.100)")
    print("="*75)

    # Preload classifier in background or upfront
    print("[*] Pre-warming Saud 3 ResNet-50 AI model weights...")
    get_classifier()
    print("[✓] AI Model ready in memory!")

    # Start TCP socket listener
    start_tcp_server("0.0.0.0", args.tcp_port)
    print(f"[✓] Inbound TCP Socket Server online at 0.0.0.0:{args.tcp_port}")

    # Start HTTP Web server
    uvicorn.run(app, host="0.0.0.0", port=args.http_port, log_level="warning")


if __name__ == "__main__":
    main()
