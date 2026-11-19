"""
End-to-End Transmission Verification Engine.
Enforces multi-layer cryptographic and steganographic validation:
1. Protocol framing and metadata sanity.
2. Anti-replay verification (monotonic sequence, 300s timestamp window, nonce uniqueness).
3. Sender identity and Ed25519 digital signature non-repudiation.
4. AES-256-GCM authenticated decryption and AEAD tag integrity.
5. SHA-256 payload digest verification.
6. Fragile 8x8 LSB-HMAC watermark integrity and spatial tamper localization.
"""

from typing import Dict, Any, Tuple, Optional
import json
import numpy as np

from src.cn.protocol.framing import MIPFrame
from src.cn.cryptography.crypto_suite import (
    AESGCMCipher,
    Ed25519Signer,
    ReplayProtector,
    compute_sha256,
    CryptoError,
    DecryptionError,
    SignatureVerificationError,
    ReplayError
)
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine


def get_canonical_header_bytes(header: Dict[str, Any]) -> bytes:
    """Extract canonical bytes of header excluding digital signature for signing/verification."""
    clean_hdr = {k: v for k, v in header.items() if k != "signature"}
    return json.dumps(clean_hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")


class TransmissionVerifier:
    """
    Multi-stage verification pipeline for medical transmission frames.
    """
    def __init__(
        self,
        trusted_public_keys: Dict[str, bytes],
        aes_cipher: AESGCMCipher,
        watermark_key: bytes,
        max_time_skew_seconds: float = 300.0
    ):
        self.trusted_public_keys = trusted_public_keys
        self.aes_cipher = aes_cipher
        self.watermark_key = watermark_key
        self.replay_protector = ReplayProtector(max_time_skew_seconds=max_time_skew_seconds)
        self.watermark_engine = FragileWatermarkEngine(block_size=8)

    def verify_frame(
        self,
        frame: MIPFrame
    ) -> Tuple[bool, str, str, Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Execute comprehensive security verification on an incoming MIPFrame.
        Returns:
            (is_valid, attack_category, failure_reason, image_or_tampered, tamper_heatmap, verified_header)
        """
        header = frame.header

        # 1. Required header fields check
        required_fields = ["sender_id", "sequence_number", "timestamp_utc", "nonce", "signature", "payload_sha256", "image_shape"]
        for field in required_fields:
            if field not in header:
                return False, "header_tampering", f"Missing required header field: '{field}'", None, None, header

        sender_id = header["sender_id"]
        seq_num = header["sequence_number"]
        timestamp_utc = float(header["timestamp_utc"])
        nonce_hex = header["nonce"]
        sig_hex = header["signature"]
        expected_sha256 = header["payload_sha256"]
        image_shape = tuple(header["image_shape"])

        # 2. Replay & Timestamp Protection
        try:
            self.replay_protector.validate_transmission(
                sender_id=sender_id,
                sequence_number=seq_num,
                timestamp_utc=timestamp_utc,
                nonce_hex=nonce_hex
            )
        except ReplayError as e:
            err_msg = str(e)
            if "expired" in err_msg:
                return False, "expired_timestamp", err_msg, None, None, header
            elif "future" in err_msg:
                return False, "future_timestamp", err_msg, None, None, header
            elif "Nonce reuse" in err_msg:
                return False, "nonce_reuse", err_msg, None, None, header
            else:
                return False, "replay_attack", err_msg, None, None, header

        # 3. Sender Identity Verification
        if sender_id not in self.trusted_public_keys:
            return False, "unknown_sender", f"Untrusted sender ID: '{sender_id}' not in authorized registry.", None, None, header

        sender_pub_key = self.trusted_public_keys[sender_id]

        # 4. Ed25519 Digital Signature Verification
        canonical_hdr_bytes = get_canonical_header_bytes(header)
        signature_target = canonical_hdr_bytes + frame.payload
        try:
            signature_bytes = bytes.fromhex(sig_hex)
            Ed25519Signer.verify(signature_target, signature_bytes, sender_pub_key)
        except SignatureVerificationError as e:
            return False, "invalid_signature", str(e), None, None, header
        except Exception as e:
            return False, "invalid_signature", f"Malformed signature format: {e}", None, None, header

        # 5. AES-256-GCM Authenticated Decryption
        try:
            nonce_bytes = bytes.fromhex(nonce_hex)
            decrypted_bytes = self.aes_cipher.decrypt(
                ciphertext=frame.payload,
                nonce=nonce_bytes,
                aad=canonical_hdr_bytes
            )
        except DecryptionError as e:
            return False, "ciphertext_tampering", str(e), None, None, header
        except Exception as e:
            return False, "ciphertext_tampering", f"Decryption exception: {e}", None, None, header

        # 6. Payload SHA-256 Integrity Check
        computed_sha256 = compute_sha256(decrypted_bytes)
        if computed_sha256 != expected_sha256:
            return False, "payload_hash_mismatch", (
                f"Decrypted payload SHA-256 mismatch: expected {expected_sha256}, got {computed_sha256}"
            ), None, None, header

        # 7. Unpack and Reshape Pixel Array
        try:
            image_np = np.frombuffer(decrypted_bytes, dtype=np.uint8).reshape(image_shape)
        except Exception as e:
            return False, "malformed_pixel_payload", f"Failed to reshape decrypted buffer to {image_shape}: {e}", None, None, header

        # 8. Fragile LSB-HMAC Watermark Integrity & Tamper Localization
        is_intact, tamper_heatmap, tamper_ratio = self.watermark_engine.verify_and_localize(
            image=image_np,
            secret_key=self.watermark_key
        )

        if not is_intact:
            attack_cat = "watermark_tampering" if tamper_ratio > 0.85 else "pixel_modification"
            reason = f"Fragile watermark verification failed: {tamper_ratio*100:.2f}% of blocks tampered."
            return False, attack_cat, reason, image_np, tamper_heatmap, header

        # SUCCESS: Transmission is 100% verified and authentic
        return True, "none", "Verification successful", image_np, None, header
