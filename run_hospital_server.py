"""
Central Hospital AI Server (Machine 1 / Receiver Node).
Listens on all network interfaces (0.0.0.0:9999) for incoming MIP-SEC-v1.0 frames.
Verifies cryptographic signatures, decrypts AES-256-GCM payloads, audits 8x8 watermarks,
and executes live ResNet-50 AI inference on valid incoming chest radiographs.
"""

import sys
import os
import socket
import argparse
import time
from pathlib import Path

# Add project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.cn.server.tcp_server import SecureTransmissionServer
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer
from src.integration.saud_best_classifier import SaudBestClassifier

# Singleton classifier instance
_classifier_instance = None

def get_classifier():
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = SaudBestClassifier()
    return _classifier_instance


def get_local_ip():
    """Get the local network IP address of this machine."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't need to be reachable, just triggers OS routing table lookup
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


def on_image_received(image_np, header):
    """Callback triggered whenever a valid, untampered radiograph is received."""
    patient_id = header.get("patient_id", "UNKNOWN")
    print("\n" + "="*70)
    print(f" [CENTRAL HOSPITAL AI SERVER] RECEIVED VALID RADIOGRAPH!")
    print(f" • Patient ID    : {patient_id}")
    print(f" • Sender Clinic : {header.get('sender_id', 'UNKNOWN')}")
    print(f" • Image Matrix  : {image_np.shape} uint8")
    print(f" • Sequence Num  : #{header.get('sequence_number', 0)}")
    print(f" • Security Audit: PASSED (Ed25519 Valid, AES-GCM Valid, Watermark 100% Intact)")
    print("="*70)
    
    # Run Live ResNet-50 Diagnosis
    print(" [*] Running Live AI Diagnostic Inference (Saud 3 Champion Model)...")
    try:
        classifier = get_classifier()
        res = classifier.predict(image_np)
        print(f" [✓] DIAGNOSTIC RESULT:")
        print(f"     Diagnosis      : {res['prediction']} ({res['clinical_risk']})")
        print(f"     Confidence     : {res['confidence_percent']:.2f}%")
        print(f"     Pneumonia Prob : {res['pneumonia_probability'] * 100:.2f}%")
        print(f"     Decision Rule  : Calibrated Bayes-Risk Threshold (tau* = {res['operating_threshold']})")
        print(f"     Inference Time : {res['timings_ms']['total_inference']:.1f} ms")
        print(f"     Clinical Action: {'IMMEDIATE ANTIBIOTIC / PEDIATRIC TRIAGE' if res['is_pneumonia'] else 'CLEARED NORMAL'}")
    except Exception as e:
        print(f" [!] AI Inference note: {e}")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Central Hospital AI Diagnosis Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host address to bind (0.0.0.0 for all interfaces)")
    parser.add_argument("--port", type=int, default=9999, help="TCP Port to listen on (default: 9999)")
    args = parser.parse_args()

    local_ip = get_local_ip()
    print("="*75)
    print("  SECURE_MIP TELE-RADIOLOGY WORKSTATION: CENTRAL HOSPITAL SERVER NODE")
    print("="*75)
    print(f" • Listening Host : {args.host}")
    print(f" • Listening Port : {args.port}")
    print(f" • Local LAN IP   : {local_ip}  <-- Enter this IP on Machine 2 (Clinic Client)!")
    print(f" • Security Suite : MIP-SEC-v1.0 (AES-256-GCM + Ed25519 + 8x8 LSB-HMAC)")
    print("="*75)

    # Initialize trusted cryptography keys (Shared Clinic Key pair)
    from cryptography.hazmat.primitives.asymmetric import ed25519
    clinic_seed = b"CLINIC_RURAL_01_ED25519_KEY_32B!"
    clinic_signer = Ed25519Signer(ed25519.Ed25519PrivateKey.from_private_bytes(clinic_seed))
    
    aes_key = b"SECURE_MIP_DIAGNOSTIC_KEY_32BYTE"[:32]
    cipher = AESGCMCipher(aes_key)
    watermark_key = b"HOSPITAL_SECRET_WATERMARK_KEY_32"[:32]

    # Pre-register trusted clinic public key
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
        host=args.host,
        port=args.port,
        verifier=verifier,
        quarantine_manager=quarantine_manager,
        on_valid_image_callback=on_image_received
    )

    server.start()
    print(f"[+] Server online! Waiting for incoming radiographs from rural clinics... (Press Ctrl+C to exit)\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[*] Shutting down Central Hospital Server...")
        server.stop()
        print("[+] Server stopped cleanly.")


if __name__ == "__main__":
    main()
