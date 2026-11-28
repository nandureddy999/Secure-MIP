"""
Rural Clinic Radiograph Scanner Client Web Server.
Port 8001: Web UI (Mediora AI Clinic Scanner & Adversarial Attack Lab)
Transmits binary MIP-SEC-v1.0 frames over TCP to Central Hospital Server (Machine 1).
"""

import sys
import os
import time
import json
import socket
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

from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.cn.protocol.framing import (
    MSG_ACK_SUCCESS,
    MSG_QUARANTINE_ALERT,
    decode_frame_from_stream
)
from src.cn.web_helpers import (
    get_local_ip,
    get_sample_catalog,
    load_and_preprocess_image,
    generate_attack_frame,
    ATTACK_CATALOG
)

# Persistent Client Crypto State
CLINIC_SEED = b"CLINIC_RURAL_01_ED25519_KEY_32B!"
CLINIC_SIGNER = Ed25519Signer(ed25519.Ed25519PrivateKey.from_private_bytes(CLINIC_SEED))
AES_KEY = b"SECURE_MIP_DIAGNOSTIC_KEY_32BYTE"[:32]
CIPHER = AESGCMCipher(AES_KEY)
WATERMARK_KEY = b"HOSPITAL_SECRET_WATERMARK_KEY_32"[:32]

CLIENT = SecureTransmissionClient(
    sender_id="CLINIC_RURAL_01",
    signer=CLINIC_SIGNER,
    aes_cipher=CIPHER,
    watermark_key=WATERMARK_KEY
)

LAST_VALID_BYTES = None
LAST_VALID_NONCE = None


def send_frame_over_tcp(host: str, port: int, raw_frame: bytes) -> Optional[Any]:
    """Connect to hospital server over TCP socket and receive response frame."""
    with socket.create_connection((host, int(port)), timeout=6.0) as sock:
        sock.sendall(raw_frame)
        try:
            resp_frame = decode_frame_from_stream(sock)
            return resp_frame
        except Exception:
            return None


# --- HTTP Handlers ---
async def handle_index(request):
    template_path = Path("app/templates/clinic_sender.html")
    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(html_content)


async def handle_status(request):
    return JSONResponse({
        "sender_id": CLIENT.sender_id,
        "sequence_number": CLIENT.sequence_number,
        "public_key_hex": CLINIC_SIGNER.public_bytes.hex(),
        "local_ip": get_local_ip(),
        "http_port": 8001
    })


async def handle_samples(request):
    samples = get_sample_catalog()
    return JSONResponse({"samples": samples})


async def handle_transmit(request):
    global LAST_VALID_BYTES, LAST_VALID_NONCE

    try:
        data = await request.json()
    except Exception:
        data = {}

    target_host = data.get("target_host", "127.0.0.1")
    target_port = int(data.get("target_port", 9999))
    attack_id = int(data.get("attack_id", 0))
    sample_id = data.get("sample_id", "sample_pneu_1")
    patient_meta = data.get("patient_meta", {})

    # Find chosen image
    samples = get_sample_catalog()
    chosen_sample = next((s for s in samples if s["id"] == sample_id), samples[0])
    img_512 = load_and_preprocess_image(chosen_sample["file_path"], 512)

    patient_id = patient_meta.get("patient_id", chosen_sample["patient_id"])

    t_start = time.time()
    psnr_val = 51.15

    if attack_id == 0:
        # Authentic Transmission
        frame, raw_frame, psnr_db = CLIENT.prepare_secured_frame(
            image_np=img_512,
            extra_metadata={
                "patient_id": patient_id,
                "age": patient_meta.get("age", chosen_sample.get("age", "")),
                "gender": patient_meta.get("gender", chosen_sample.get("gender", "")),
                "modality": patient_meta.get("modality", chosen_sample.get("modality", "CR")),
                "priority": patient_meta.get("priority", chosen_sample.get("priority", "Routine")),
                "clinical_notes": patient_meta.get("notes", chosen_sample.get("notes", ""))
            }
        )
        psnr_val = float(psnr_db)
        LAST_VALID_BYTES = raw_frame
        LAST_VALID_NONCE = frame.header.get("nonce")
        threat_desc = "None (Authentic Transmission)"
    else:
        # Adversarial Attack Simulation
        raw_frame, threat_desc = generate_attack_frame(
            attack_id=attack_id,
            client=CLIENT,
            img_512=img_512,
            signer=CLINIC_SIGNER,
            cipher=CIPHER,
            watermark_key=WATERMARK_KEY,
            last_valid_bytes=LAST_VALID_BYTES,
            last_valid_nonce=LAST_VALID_NONCE
        )

    # Transmit over TCP to hospital server
    try:
        resp = send_frame_over_tcp(target_host, target_port, raw_frame)
        latency_ms = round((time.time() - t_start) * 1000.0, 1)

        if resp is None:
            return JSONResponse({
                "ack_status": "QUARANTINED",
                "attack_id": attack_id,
                "reason": "Connection dropped / TCP frame rejected immediately by server gatekeeper.",
                "latency_ms": latency_ms,
                "psnr_db": psnr_val,
                "wire_bytes": len(raw_frame)
            })

        resp_hdr = resp.header or {}
        status = resp_hdr.get("status", "ACCEPTED" if resp.msg_type == MSG_ACK_SUCCESS else "QUARANTINED")

        return JSONResponse({
            "ack_status": status,
            "attack_id": attack_id,
            "incident_id": resp_hdr.get("incident_id"),
            "attack_category": resp_hdr.get("attack_category"),
            "reason": resp_hdr.get("reason") or resp_hdr.get("message") or "Frame verified successfully",
            "latency_ms": latency_ms,
            "psnr_db": psnr_val,
            "wire_bytes": len(raw_frame),
            "threat_desc": threat_desc
        })

    except Exception as e:
        return JSONResponse({
            "ack_status": "SOCKET_ERROR",
            "reason": f"TCP Connection error to {target_host}:{target_port}: {e}",
            "latency_ms": round((time.time() - t_start) * 1000.0, 1)
        }, status_code=500)


async def handle_batch_attacks(request):
    """Run all 12 attacks sequentially over TCP against Central Hospital Server."""
    try:
        data = await request.json()
    except Exception:
        data = {}

    target_host = data.get("target_host", "127.0.0.1")
    target_port = int(data.get("target_port", 9999))
    sample_id = data.get("sample_id", "sample_pneu_1")

    samples = get_sample_catalog()
    chosen_sample = next((s for s in samples if s["id"] == sample_id), samples[0])
    img_512 = load_and_preprocess_image(chosen_sample["file_path"], 512)

    # First send 1 valid frame so replay & nonce attacks have valid baseline
    valid_frame, valid_raw, _ = CLIENT.prepare_secured_frame(img_512)
    last_valid_bytes = valid_raw
    last_valid_nonce = valid_frame.header.get("nonce")
    try:
        send_frame_over_tcp(target_host, target_port, valid_raw)
    except Exception:
        pass

    results = []
    quarantined_count = 0

    for atk_id in range(1, 13):
        raw_atk, threat = generate_attack_frame(
            attack_id=atk_id,
            client=CLIENT,
            img_512=img_512,
            signer=CLINIC_SIGNER,
            cipher=CIPHER,
            watermark_key=WATERMARK_KEY,
            last_valid_bytes=last_valid_bytes,
            last_valid_nonce=last_valid_nonce
        )

        try:
            resp = send_frame_over_tcp(target_host, target_port, raw_atk)
            if resp is None:
                status = "QUARANTINED"
                cat = "framing_rejection"
                reason = "Socket dropped / packet rejected"
            else:
                hdr = resp.header or {}
                status = hdr.get("status", "QUARANTINED")
                cat = hdr.get("attack_category", "intercepted")
                reason = hdr.get("reason", "Security violation")

            if status == "QUARANTINED":
                quarantined_count += 1

            results.append({
                "attack_id": atk_id,
                "title": ATTACK_CATALOG[atk_id]["title"],
                "status": status,
                "attack_category": cat,
                "reason": reason
            })
        except Exception as e:
            results.append({
                "attack_id": atk_id,
                "title": ATTACK_CATALOG[atk_id]["title"],
                "status": "QUARANTINED",
                "attack_category": "connection_error",
                "reason": str(e)
            })
            quarantined_count += 1

    return JSONResponse({
        "total_tested": 12,
        "quarantined_count": quarantined_count,
        "intercept_rate": f"{(quarantined_count / 12) * 100:.1f}%",
        "results": results
    })


routes = [
    Route("/", handle_index, methods=["GET"]),
    Route("/api/status", handle_status, methods=["GET"]),
    Route("/api/samples", handle_samples, methods=["GET"]),
    Route("/api/transmit", handle_transmit, methods=["POST"]),
    Route("/api/batch_attacks", handle_batch_attacks, methods=["POST"])
]

app = Starlette(routes=routes)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Mediora Rural Clinic Scanner Client")
    parser.add_argument("--port", type=int, default=8001, help="Web UI port (default: 8001)")
    args = parser.parse_args()

    local_ip = get_local_ip()

    print("="*75)
    print("  MEDIORA AI HEALTHCARE WORKSTATION: RURAL CLINIC CLIENT NODE")
    print("="*75)
    print(f" • Web Console URL  : http://0.0.0.0:{args.port} (or http://{local_ip}:{args.port})")
    print(f" • Clinic Sender ID : CLINIC_RURAL_01")
    print(f" • Supported Attacks: All 12 Adversarial Attack Vectors")
    print(f" • Cross-Machine LAN: Configurable destination server IP in Web UI!")
    print("="*75)

    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
