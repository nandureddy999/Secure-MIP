"""
Web Helper Utilities for Mediora AI Tele-Radiology Interfaces.
Provides:
- Base64 image encoding and decoding.
- Tamper localization visual heatmap generation.
- Default sample radiograph catalog with thumbnails.
- Local network IP detection.
- Attack generation routines for the 12 adversarial vectors.
"""

import sys
import os
import socket
import base64
import time
import copy
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path

import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer, compute_sha256
from src.cn.protocol.framing import (
    MSG_IMAGE_TRANSMISSION,
    encode_frame,
    decode_frame_from_stream
)
from src.cn.verification.verifier import get_canonical_header_bytes
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine

# Full 12 Attack Catalog
ATTACK_CATALOG = {
    1: {
        "id": 1,
        "name": "ciphertext_modification",
        "title": "AES-GCM Payload Bit-Flip",
        "category": "Cryptographic Integrity",
        "threat": "Single-bit flip in AES-256-GCM encrypted payload simulating active MITM wire tampering.",
        "expected_response": "GCM Authentication Tag Mismatch -> Instant Quarantine"
    },
    2: {
        "id": 2,
        "name": "header_modification",
        "title": "Metadata Header Tampering",
        "category": "Header Authenticity",
        "threat": "Patient ID altered in protocol header after Ed25519 digital signature was generated.",
        "expected_response": "Ed25519 Digital Signature Verification Failure"
    },
    3: {
        "id": 3,
        "name": "invalid_signature",
        "title": "Ed25519 Signature Forgery",
        "category": "Cryptographic Identity",
        "threat": "Corrupted 64-byte Ed25519 elliptic-curve signature simulating forged transmitter credentials.",
        "expected_response": "Signature Verification Rejected"
    },
    4: {
        "id": 4,
        "name": "unknown_sender",
        "title": "Rogue Unauthorized Node",
        "category": "Access Control",
        "threat": "Frame transmitted by unregistered node ('ROGUE_HACKER_NODE') with unauthorized public key.",
        "expected_response": "Untrusted Sender ID Rejected by Gatekeeper"
    },
    5: {
        "id": 5,
        "name": "replay_attack",
        "title": "Cryptographic Replay Attack",
        "category": "Anti-Replay Protection",
        "threat": "Re-transmission of a previously accepted valid frame to duplicate historical patient records.",
        "expected_response": "Strict Monotonic Sequence / Duplicate Nonce Intercepted"
    },
    6: {
        "id": 6,
        "name": "pixel_modification",
        "title": "Spatial Lesion Injection",
        "category": "Steganographic Watermarking",
        "threat": "40x40 synthetic dense nodule lesion injected into right lung tissue (bypasses cipher by re-encrypting).",
        "expected_response": "8x8 Fragile LSB Watermark Broken -> Spatial Red Heatmap"
    },
    7: {
        "id": 7,
        "name": "watermark_stripping",
        "title": "LSB Watermark Stripping",
        "category": "Steganographic Watermarking",
        "threat": "Adversary strips bit-plane 0 (zeroes all LSBs) across entire image matrix.",
        "expected_response": "100% Watermark Block Mismatch Detected"
    },
    8: {
        "id": 8,
        "name": "frame_truncation",
        "title": "Premature TCP Cutoff",
        "category": "Network Framing",
        "threat": "Network stream truncated mid-flight (TCP segment drop or malicious connection severance).",
        "expected_response": "Protocol Framing Truncation Error Quarantined"
    },
    9: {
        "id": 9,
        "name": "malformed_magic",
        "title": "Malformed Protocol Magic",
        "category": "Network Framing",
        "threat": "Protocol preamble corrupted (b'XXXX' wire magic instead of valid b'MIPS').",
        "expected_response": "InvalidMagicError -> Connection Rejected"
    },
    10: {
        "id": 10,
        "name": "expired_timestamp",
        "title": "Expired Stale Timestamp",
        "category": "Temporal Validity",
        "threat": "Packet generated with timestamp 600 seconds in past simulating delayed retransmission.",
        "expected_response": "Timestamp Window Expiry Violation"
    },
    11: {
        "id": 11,
        "name": "future_timestamp",
        "title": "Future Clock Skew Attack",
        "category": "Temporal Validity",
        "threat": "Packet timestamp set 600 seconds in future simulating client clock spoofing.",
        "expected_response": "Future Clock Skew Violation Quarantined"
    },
    12: {
        "id": 12,
        "name": "nonce_reuse",
        "title": "Nonce Collision Attack",
        "category": "Anti-Replay Protection",
        "threat": "Re-using an active 96-bit AES-GCM IV/nonce with a new sequence number.",
        "expected_response": "GCM Nonce Collision Prevention Intercepted"
    }
}


def get_local_ip() -> str:
    """Determine the LAN IP address of this machine."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


def cv2_to_base64_png(img_np: np.ndarray) -> str:
    """Encode OpenCV/NumPy image array to base64 PNG data URI."""
    if img_np is None:
        return ""
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    success, buffer = cv2.imencode(".png", img_np)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def base64_png_to_cv2(data_uri: str) -> Optional[np.ndarray]:
    """Decode base64 PNG/JPEG data URI to grayscale OpenCV array."""
    try:
        if "," in data_uri:
            data_uri = data_uri.split(",", 1)[1]
        raw_bytes = base64.b64decode(data_uri)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception:
        return None


def make_tamper_overlay(img_np: np.ndarray, heatmap_np: Optional[np.ndarray]) -> np.ndarray:
    """
    Generate vivid neon red overlay on tampered 8x8 blocks.
    Returns RGB image suitable for visualization.
    """
    if img_np is None:
        return np.zeros((512, 512, 3), dtype=np.uint8)

    if len(img_np.shape) == 2:
        rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
    else:
        rgb = img_np.copy()

    if heatmap_np is None:
        return rgb

    h, w = rgb.shape[:2]
    # Check if any blocks failed
    mask = heatmap_np > 0.01
    if np.any(mask):
        mask_cut = mask[:h, :w]
        overlay = rgb.copy()
        # Bright neon crimson/red overlay: [255, 30, 60]
        overlay[mask_cut] = [255, 30, 60]
        blended = cv2.addWeighted(overlay, 0.70, rgb, 0.30, 0)
        return blended
    return rgb


def load_and_preprocess_image(file_path: str, target_size: int = 512) -> np.ndarray:
    """Load image from disk and resize/letterbox to (target_size, target_size) uint8."""
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = (np.random.rand(target_size, target_size) * 255).astype(np.uint8)
    if img.shape[0] != target_size or img.shape[1] != target_size:
        # Standard letterbox resizing
        h, w = img.shape
        scale = target_size / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        pad_img = np.zeros((target_size, target_size), dtype=np.uint8)
        yo = (target_size - nh) // 2
        xo = (target_size - nw) // 2
        pad_img[yo:yo+nh, xo:xo+nw] = resized
        return pad_img
    return img


def get_sample_catalog() -> List[Dict[str, Any]]:
    """Return catalog of representative sample radiographs with base64 thumbnails."""
    samples = [
        {
            "id": "sample_pneu_1",
            "name": "Bacterial Lobar Pneumonia",
            "type": "PNEUMONIA",
            "clinical_class": "Pneumonia (High Clinical Risk)",
            "patient_id": "PT-2026-PEDI-4091",
            "age": "4 years",
            "gender": "Male",
            "modality": "CR (Computed Radiography)",
            "priority": "STAT - Pediatric Intensive Care",
            "notes": "High fever 39.4°C, grunting respiration, right lower lobe opacity with air bronchograms.",
            "file_path": "data/raw/chest_xray/test/PNEUMONIA/person100_bacteria_475.jpeg"
        },
        {
            "id": "sample_pneu_2",
            "name": "Bilateral Interstitial Opacity",
            "type": "PNEUMONIA",
            "clinical_class": "Pneumonia (High Clinical Risk)",
            "patient_id": "PT-2026-PEDI-4092",
            "age": "2 years",
            "gender": "Female",
            "modality": "DX (Digital Radiography)",
            "priority": "STAT - Urgent Pediatric Triage",
            "notes": "Tachypneic (RR 52/min), bilateral peri-hilar bronchial cuffing, diffuse alveolar infiltrates.",
            "file_path": "data/raw/chest_xray/test/PNEUMONIA/person100_bacteria_480.jpeg"
        },
        {
            "id": "sample_norm_1",
            "name": "Clear Pediatric Radiograph",
            "type": "NORMAL",
            "clinical_class": "Normal (Low Clinical Risk)",
            "patient_id": "PT-2026-NORM-1001",
            "age": "5 years",
            "gender": "Female",
            "modality": "CR (Computed Radiography)",
            "priority": "Routine Outpatient",
            "notes": "Well-expanded lung fields, sharp costophrenic angles, normal cardiothoracic ratio, clear parenchymal architecture.",
            "file_path": "data/raw/chest_xray/test/NORMAL/IM-0001-0001.jpeg"
        },
        {
            "id": "sample_norm_2",
            "name": "Normal Baseline Lung Scan",
            "type": "NORMAL",
            "clinical_class": "Normal (Low Clinical Risk)",
            "patient_id": "PT-2026-NORM-1002",
            "age": "3 years",
            "gender": "Male",
            "modality": "DX (Digital Radiography)",
            "priority": "Routine Follow-up",
            "notes": "Pre-operative evaluation. Clear vascular markings, unremarkable mediastinum, no focal consolidations or pleural effusion.",
            "file_path": "data/raw/chest_xray/test/NORMAL/IM-0003-0001.jpeg"
        }
    ]

    for s in samples:
        if os.path.exists(s["file_path"]):
            img_512 = load_and_preprocess_image(s["file_path"], 512)
            # Create a compact thumbnail (128x128)
            thumb = cv2.resize(img_512, (128, 128), interpolation=cv2.INTER_AREA)
            s["thumbnail_base64"] = cv2_to_base64_png(thumb)
            s["image_base64"] = cv2_to_base64_png(img_512)
            s["shape"] = list(img_512.shape)
        else:
            s["thumbnail_base64"] = ""
            s["image_base64"] = ""
            s["shape"] = [512, 512]

    return samples


def generate_attack_frame(
    attack_id: int,
    client: SecureTransmissionClient,
    img_512: np.ndarray,
    signer: Ed25519Signer,
    cipher: AESGCMCipher,
    watermark_key: bytes,
    last_valid_bytes: Optional[bytes] = None,
    last_valid_nonce: Optional[str] = None
) -> Tuple[bytes, str]:
    """
    Generate raw wire frame bytes for any of the 12 adversarial attacks.
    """
    wm_engine = FragileWatermarkEngine(block_size=8)
    watermarked_clean, _ = wm_engine.embed_watermark(img_512, watermark_key)

    if attack_id == 1:
        # 1. Ciphertext Modification: bit-flip in encrypted payload
        frame, raw_bytes, _ = client.prepare_secured_frame(img_512)
        raw_list = bytearray(raw_bytes)
        raw_list[-50] ^= 0x01
        return bytes(raw_list), "Flipped bit in AES-GCM payload"

    elif attack_id == 2:
        # 2. Header Modification: change patient ID after signing
        frame, _, _ = client.prepare_secured_frame(img_512)
        tampered_hdr = copy.deepcopy(frame.header)
        tampered_hdr["patient_id"] = "MALICIOUS_PATIENT_HACK_99"
        raw_bytes = encode_frame(frame.msg_type, tampered_hdr, frame.payload)
        return raw_bytes, "Altered patient_id in header metadata"

    elif attack_id == 3:
        # 3. Invalid Ed25519 Signature
        frame, _, _ = client.prepare_secured_frame(img_512)
        tampered_hdr = copy.deepcopy(frame.header)
        sig_bytes = bytearray.fromhex(tampered_hdr["signature"])
        sig_bytes[-3] ^= 0xFF
        tampered_hdr["signature"] = sig_bytes.hex()
        raw_bytes = encode_frame(frame.msg_type, tampered_hdr, frame.payload)
        return raw_bytes, "Corrupted 64-byte Ed25519 signature"

    elif attack_id == 4:
        # 4. Unknown / Untrusted Sender
        rogue_signer = Ed25519Signer()
        rogue_client = SecureTransmissionClient("ROGUE_HACKER_NODE", rogue_signer, cipher, watermark_key)
        frame, raw_bytes, _ = rogue_client.prepare_secured_frame(img_512)
        return raw_bytes, "Transmitted from unauthorized ROGUE_HACKER_NODE"

    elif attack_id == 5:
        # 5. Replay Attack: Retransmit identical previously accepted frame
        if last_valid_bytes is not None:
            return last_valid_bytes, "Replaying identical previously accepted frame (duplicate sequence & nonce)"
        else:
            frame, raw_bytes, _ = client.prepare_secured_frame(img_512)
            tampered_hdr = copy.deepcopy(frame.header)
            tampered_hdr["sequence_number"] = max(1, client.sequence_number - 2)
            raw_nonce = bytes.fromhex(tampered_hdr["nonce"])
            aad = get_canonical_header_bytes(tampered_hdr)
            ct = cipher.cipher.encrypt(raw_nonce, watermarked_clean.tobytes(), aad)
            tampered_hdr["signature"] = signer.sign(aad + ct).hex()
            return encode_frame(MSG_IMAGE_TRANSMISSION, tampered_hdr, ct), "Replayed stale sequence number"

    elif attack_id == 6:
        # 6. Spatial Pixel Tampering: Injected lesion in lung tissue
        tampered_img = img_512.copy()
        tampered_img[200:240, 140:180] = 230  # 40x40 artificial dense lesion
        pixel_bytes = tampered_img.tobytes()
        client.sequence_number += 1
        hdr = {
            "sender_id": client.sender_id,
            "sequence_number": client.sequence_number,
            "timestamp_utc": time.time(),
            "image_shape": list(img_512.shape),
            "payload_sha256": compute_sha256(pixel_bytes),
            "patient_id": "PATIENT-PEDIATRIC-4091"
        }
        raw_nonce = cipher.encrypt(b"x")[1]
        hdr["nonce"] = raw_nonce.hex()
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, pixel_bytes, aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Injected 40x40 synthetic lesion into right lung (breaks 8x8 LSB watermark)"

    elif attack_id == 7:
        # 7. Watermark Stripping: Zero out bit-plane 0
        stripped = watermarked_clean.copy() & 0xFE
        pixel_bytes = stripped.tobytes()
        client.sequence_number += 1
        hdr = {
            "sender_id": client.sender_id,
            "sequence_number": client.sequence_number,
            "timestamp_utc": time.time(),
            "image_shape": list(img_512.shape),
            "payload_sha256": compute_sha256(pixel_bytes),
            "patient_id": "PATIENT-PEDIATRIC-4091"
        }
        raw_nonce = cipher.encrypt(b"x")[1]
        hdr["nonce"] = raw_nonce.hex()
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, pixel_bytes, aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Zeroed out all least significant bits (watermark stripping)"

    elif attack_id == 8:
        # 8. Frame Truncation: Cut TCP payload in half
        frame, raw_bytes, _ = client.prepare_secured_frame(img_512)
        return raw_bytes[:len(raw_bytes)//2], "Truncated TCP frame (premature stream cutoff)"

    elif attack_id == 9:
        # 9. Malformed Protocol Magic
        frame, raw_bytes, _ = client.prepare_secured_frame(img_512)
        raw_atk = b"XXXX" + raw_bytes[4:]
        return raw_atk, "Corrupted wire magic bytes (b'XXXX' instead of b'MIPS')"

    elif attack_id == 10:
        # 10. Expired Timestamp (10 minutes ago)
        frame, _, _ = client.prepare_secured_frame(img_512)
        client.sequence_number += 1
        hdr = copy.deepcopy(frame.header)
        hdr["sequence_number"] = client.sequence_number
        hdr["timestamp_utc"] = time.time() - 600.0  # 10 minutes in past
        raw_nonce = bytes.fromhex(hdr["nonce"])
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, watermarked_clean.tobytes(), aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Packet timestamp 600s in past (stale replay)"

    elif attack_id == 11:
        # 11. Future Timestamp (10 minutes in future)
        frame, _, _ = client.prepare_secured_frame(img_512)
        client.sequence_number += 1
        hdr = copy.deepcopy(frame.header)
        hdr["sequence_number"] = client.sequence_number
        hdr["timestamp_utc"] = time.time() + 600.0  # 10 minutes in future
        raw_nonce = bytes.fromhex(hdr["nonce"])
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, watermarked_clean.tobytes(), aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Packet timestamp 600s in future (clock skew)"

    elif attack_id == 12:
        # 12. Nonce Collision Attack (Re-using active registered nonce)
        frame, _, _ = client.prepare_secured_frame(img_512)
        client.sequence_number += 1
        hdr = copy.deepcopy(frame.header)
        hdr["sequence_number"] = client.sequence_number
        hdr["timestamp_utc"] = time.time()
        if last_valid_nonce:
            hdr["nonce"] = last_valid_nonce
        raw_nonce = bytes.fromhex(hdr["nonce"])
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, watermarked_clean.tobytes(), aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Reused registered active nonce with new sequence number"

    return b"", "Unknown attack"
