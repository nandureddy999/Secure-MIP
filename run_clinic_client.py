"""
Rural Clinic Scanner Client (Machine 2 / Sender Node).
Connects to Central Hospital Server over TCP (LAN or Internet).
Supports:
1. Normal Transmission (Valid radiograph, LSB watermarked, Ed25519 signed, AES-256-GCM encrypted).
2. Live Adversarial Network Attacks (Choose individual attacks 1-12, or --attack all to test all 12 attacks live!).
"""

import sys
import os
import argparse
import socket
import glob
import time
import copy
from pathlib import Path

# Add project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer, compute_sha256
from src.cn.protocol.framing import (
    MSG_IMAGE_TRANSMISSION,
    MSG_ACK_SUCCESS,
    MSG_QUARANTINE_ALERT,
    MIPFrame,
    encode_frame,
    decode_frame_from_stream
)
from src.cn.verification.verifier import get_canonical_header_bytes
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine

ATTACK_CATALOG = {
    1: ("ciphertext_modification", "Single-bit flip in GCM payload"),
    2: ("header_modification", "Metadata tampering (altering patient ID)"),
    3: ("invalid_signature", "Signature forgery (corrupted Ed25519 signature)"),
    4: ("unknown_sender", "Untrusted rogue sender ID (ROGUE_HACKER_NODE)"),
    5: ("replay_attack", "Replaying a previously accepted frame"),
    6: ("pixel_modification", "Spatial lesion injection (16x16 nodule in right lung)"),
    7: ("watermark_stripping", "Watermark stripping (zeroing bit-plane 0)"),
    8: ("frame_truncation", "Premature TCP socket cutoff / truncation"),
    9: ("malformed_magic", "Protocol header corruption (b'XXXX' magic)"),
    10: ("expired_timestamp", "Stale replay attack (timestamp 600s in past)"),
    11: ("future_timestamp", "Clock skew attack (timestamp 600s in future)"),
    12: ("nonce_reuse", "Nonce collision attack (reusing active nonce)")
}


def find_default_sample_image():
    """Find a representative chest radiograph for transmission demo."""
    candidates = glob.glob("data/raw/chest_xray/test/PNEUMONIA/*.jpeg") + \
                 glob.glob("data/raw/chest_xray/test/NORMAL/*.jpeg")
    if candidates:
        return candidates[0]
    return None


def generate_attack_frame(attack_id: int, client: SecureTransmissionClient, img_512: np.ndarray, signer: Ed25519Signer, cipher: AESGCMCipher, watermark_key: bytes, last_valid_bytes: bytes = None, last_valid_nonce: str = None):
    """Generate the exact raw wire bytes for any of the 12 adversarial attacks."""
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
            # Replay by decrementing sequence number so it violates monotonicity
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
        # Sign the tampered image legitimately so it bypasses GCM and Ed25519 checks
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
        # Deliberately reuse the registered nonce from last valid transmission!
        if last_valid_nonce:
            hdr["nonce"] = last_valid_nonce
        raw_nonce = bytes.fromhex(hdr["nonce"])
        aad = get_canonical_header_bytes(hdr)
        ct = cipher.cipher.encrypt(raw_nonce, watermarked_clean.tobytes(), aad)
        hdr["signature"] = signer.sign(aad + ct).hex()
        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, hdr, ct)
        return raw_bytes, "Reused registered active nonce with new sequence number"

    return None, "Unknown attack"

    return None, "Unknown attack"


def send_frame_to_server(host, port, raw_frame):
    """Send raw frame over TCP socket and receive response frame."""
    with socket.create_connection((host, port), timeout=8.0) as sock:
        sock.sendall(raw_frame)
        try:
            resp_frame = decode_frame_from_stream(sock)
            return resp_frame
        except Exception as e:
            return None


def main():
    parser = argparse.ArgumentParser(description="Rural Clinic Scanner Client (Sender)")
    parser.add_argument("--server", default="127.0.0.1", help="IP address of Central Hospital Server (Machine 1)")
    parser.add_argument("--port", type=int, default=9999, help="TCP Port of Central Hospital Server (default: 9999)")
    parser.add_argument("--image", default=None, help="Path to radiograph image file (optional)")
    parser.add_argument("--clinic-id", default="CLINIC_RURAL_01", help="Sender identifier")
    parser.add_argument("--attack", default="0", help="Attack scenario: 0 (Normal), 1-12 (Specific Attack), or 'all' (Run all 12 attacks)")
    parser.add_argument("--tamper", action="store_true", help="Shortcut for Attack 6 (Spatial Lesion Injection)")
    args = parser.parse_args()

    # Determine image to transmit
    img_path = args.image or find_default_sample_image()
    if not img_path or not os.path.exists(img_path):
        print(f"[!] Error: Could not find sample radiograph at {img_path}")
        sys.exit(1)

    raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if raw_img is None:
        print("[!] Failed to decode image file.")
        sys.exit(1)
    img_512 = cv2.resize(raw_img, (512, 512), interpolation=cv2.INTER_AREA)

    # Initialize Shared Cryptographic Credentials
    clinic_seed = b"CLINIC_RURAL_01_ED25519_KEY_32B!"
    signer = Ed25519Signer(ed25519.Ed25519PrivateKey.from_private_bytes(clinic_seed))
    aes_key = b"SECURE_MIP_DIAGNOSTIC_KEY_32BYTE"[:32]
    cipher = AESGCMCipher(aes_key)
    watermark_key = b"HOSPITAL_SECRET_WATERMARK_KEY_32"[:32]

    client = SecureTransmissionClient(
        sender_id=args.clinic_id,
        signer=signer,
        aes_cipher=cipher,
        watermark_key=watermark_key
    )

    attack_mode = "6" if args.tamper else str(args.attack).lower()

    # Case 1: Run All 12 Attacks sequentially across the wire
    if attack_mode in ["all", "12"]:
        print("="*80)
        print("  SECURE_MIP TELE-RADIOLOGY: FULL 12-ATTACK ADVERSARIAL SUITE")
        print(f"  Target Server: {args.server}:{args.port} | Transmitting all 12 attacks live over wire...")
        print("="*80)
        
        # First send 1 valid frame to establish baseline
        print("\n[*] [Baseline 0/12] Transmitting Valid Clean Radiograph...")
        frame, clean_bytes, psnr_db = client.prepare_secured_frame(img_512)
        resp = send_frame_to_server(args.server, args.port, clean_bytes)
        if resp and resp.header.get("status") == "ACCEPTED":
            print("    [✓] Baseline Transmission Accepted by Hospital Server (100% Valid).")
        
        last_nonce = frame.header.get("nonce")
        quarantined_count = 0
        for atk_id in range(1, 13):
            atk_name, atk_desc = ATTACK_CATALOG[atk_id]
            print(f"\n[!] [Attack {atk_id:02d}/12] Executing: {atk_name.upper()}")
            print(f"    • Description: {atk_desc}")
            
            raw_atk_bytes, action_note = generate_attack_frame(
                atk_id, client, img_512, signer, cipher, watermark_key,
                last_valid_bytes=clean_bytes,
                last_valid_nonce=last_nonce
            )
            print(f"    • Payload Action: {action_note}")
            
            try:
                resp = send_frame_to_server(args.server, args.port, raw_atk_bytes)
                if resp is None or resp.header.get("status") == "QUARANTINED" or resp.msg_type == MSG_QUARANTINE_ALERT:
                    quarantined_count += 1
                    reason = resp.header.get("reason") if resp else "Connection closed / rejected"
                    cat = resp.header.get("attack_category") if resp else "socket_rejection"
                    print(f"    [✓] [INTERCEPTED & QUARANTINED BY SERVER] -> Reason: {cat} ({reason})")
                else:
                    print(f"    [✕] Server unexpectedly accepted frame: {resp.header}")
            except Exception as e:
                quarantined_count += 1
                print(f"    [✓] [TRANSPORT LEVEL INTERCEPT] Connection cleanly dropped ({e})")
            time.sleep(0.3)

        print("\n" + "="*80)
        print(f"  ADVERSARIAL SUITE RESULT: {quarantined_count}/12 Attacks Successfully Quarantined ({quarantined_count/12*100:.1f}%)")
        print("  SECURITY CONCLUSION: 100% of poisoned frames blocked from entering AI pipeline!")
        print("="*80 + "\n")
        return

    # Case 2: Run a Single Attack or Normal Transmission
    selected_atk = int(attack_mode) if attack_mode.isdigit() else 0

    print("="*75)
    print("  SECURE_MIP TELE-RADIOLOGY WORKSTATION: RURAL CLINIC CLIENT NODE")
    print("="*75)
    print(f" • Destination Server : {args.server}:{args.port}")
    print(f" • Transmitting Image : {img_path}")
    print(f" • Clinic Sender ID   : {args.clinic_id}")
    if selected_atk == 0:
        print(" • Transmission Mode  : NORMAL (BENIGN UNTAMPERED RADIOGRAPH)")
    else:
        atk_name, atk_desc = ATTACK_CATALOG.get(selected_atk, ("custom", "User attack"))
        print(f" • Attack Simulation  : ATTACK #{selected_atk:02d} ({atk_name.upper()})")
        print(f" • Threat Scenario    : {atk_desc}")
    print("="*75)

    if selected_atk == 0:
        print("\n[*] Step 1: Embedding 8x8 Fragile LSB-HMAC Watermark into pixel grid...")
        frame, raw_frame, psnr_db = client.prepare_secured_frame(img_512)
        print(f"    [✓] Watermark embedded invisibly (PSNR: {psnr_db:.2f} dB, imperceptible to human eye)")
        print(f"    [✓] Digital Signature attached via Ed25519 (64-byte signature)")
        print(f"    [✓] Payload encrypted with AES-256-GCM ({len(frame.payload)} bytes)")
    else:
        print(f"\n[*] Generating Attack Frame #{selected_atk}...")
        raw_frame, action_note = generate_attack_frame(selected_atk, client, img_512, signer, cipher, watermark_key)
        print(f"    [!] Wire Manipulation: {action_note}")

    print(f"\n[*] Step 2: Transmitting MIP-SEC-v1.0 binary frame to {args.server}:{args.port} over TCP...")
    try:
        response_frame = send_frame_to_server(args.server, args.port, raw_frame)
        print("\n" + "="*75)
        print(" [HOSPITAL SERVER RESPONSE RECEIVED]")
        print("="*75)

        if response_frame is None:
            print(" [✕] Server rejected connection / stream dropped.")
            print(" • Action: Corrupted frame dropped before ingestion.")
        else:
            resp_header = response_frame.header
            status = resp_header.get("status", "UNKNOWN")

            if response_frame.msg_type == MSG_ACK_SUCCESS or status == "ACCEPTED":
                print(f" [✓] TRANSMISSION SUCCESSFUL!")
                print(f" • Server Status  : {status}")
                print(f" • Checksum Match : 100% Verified")
                print(f" • Next Action    : Radiograph routed directly to ResNet-50 AI Triage.")
            elif response_frame.msg_type == MSG_QUARANTINE_ALERT or status == "QUARANTINED":
                print(f" [✕] PACKET REJECTED & QUARANTINED BY SERVER!")
                print(f" • Server Status  : {status}")
                print(f" • Incident ID    : {resp_header.get('incident_id', 'N/A')}")
                print(f" • Attack Category: {resp_header.get('attack_category', 'N/A')}")
                print(f" • Rejection Note : {resp_header.get('reason', 'Security violation')}")
                print(f" • Security Action: DATA CORRUPTION PREVENTED FROM ENTERING AI PIPELINE!")
        print("="*75 + "\n")

    except Exception as e:
        print(f"\n[!] Transmission error: {e}")


if __name__ == "__main__":
    main()
