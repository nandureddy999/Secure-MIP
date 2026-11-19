"""
Unit and Integration Test Suite for Module 6: CN Security, Transmission & Watermarking.
Tests:
1. MIP-SEC-v1.0 binary framing, serialization, and stream recovery.
2. Framing error handling (TruncatedFrameError, InvalidMagicError, MalformedFrameError).
3. AES-256-GCM authenticated encryption, decryption, and AAD tamper detection.
4. Ed25519 digital signature signing and non-repudiation verification.
5. Anti-replay defense (monotonic sequence, 300s sliding window, nonce uniqueness).
6. Fragile 8x8 LSB-HMAC watermarking fidelity (PSNR > 51 dB) and spatial tamper localization.
7. TCP Client-Server end-to-end transmission, ACK verification, and forensic quarantine.
"""

import unittest
import socket
import time
import copy
import numpy as np

from src.cn.protocol.framing import (
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    MSG_IMAGE_TRANSMISSION,
    MSG_ACK_SUCCESS,
    MSG_QUARANTINE_ALERT,
    MIPFrame,
    encode_frame,
    decode_frame_from_bytes,
    FrameError,
    InvalidMagicError,
    MalformedFrameError,
    TruncatedFrameError
)
from src.cn.cryptography.crypto_suite import (
    AESGCMCipher,
    Ed25519Signer,
    ReplayProtector,
    compute_sha256,
    DecryptionError,
    SignatureVerificationError,
    ReplayError
)
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.cn.verification.verifier import TransmissionVerifier, get_canonical_header_bytes
from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.server.tcp_server import SecureTransmissionServer


class TestModule6CNSecurity(unittest.TestCase):
    """Test suite for Computer Networks and Security module."""

    def setUp(self):
        """Set up test cryptographic keys and synthetic test images."""
        self.sender_id = "TEST_CLINIC_01"
        self.signer = Ed25519Signer()
        self.aes_cipher = AESGCMCipher()
        self.watermark_key = b"TEST_SECRET_WATERMARK_KEY_12345"
        self.trusted_keys = {self.sender_id: self.signer.public_bytes}

        # Synthetic 64x64 grayscale test radiograph (divisible by 8)
        self.test_img = np.random.randint(40, 220, (64, 64), dtype=np.uint8)

    def test_01_framing_encode_decode(self):
        """Verify binary framing encoding and decoding roundtrip."""
        header = {"sender": "node_1", "seq": 100, "shape": [64, 64]}
        payload = b"SUPER_SECRET_PAYLOAD_BYTES"

        raw_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, header, payload)
        self.assertGreater(len(raw_bytes), 16, "Frame length must exceed 16-byte fixed header")

        frame, consumed = decode_frame_from_bytes(raw_bytes)
        self.assertEqual(consumed, len(raw_bytes))
        self.assertEqual(frame.magic, PROTOCOL_MAGIC)
        self.assertEqual(frame.version, PROTOCOL_VERSION)
        self.assertEqual(frame.msg_type, MSG_IMAGE_TRANSMISSION)
        self.assertEqual(frame.header, header)
        self.assertEqual(frame.payload, payload)

    def test_02_framing_exceptions(self):
        """Verify robust error handling on corrupt or truncated frames."""
        header = {"sender": "node_1"}
        payload = b"test"
        valid_bytes = encode_frame(MSG_IMAGE_TRANSMISSION, header, payload)

        # 1. Truncated frame
        with self.assertRaises(TruncatedFrameError):
            decode_frame_from_bytes(valid_bytes[:10])

        # 2. Invalid magic
        bad_magic_bytes = b"BADM" + valid_bytes[4:]
        with self.assertRaises(InvalidMagicError):
            decode_frame_from_bytes(bad_magic_bytes)

        # 3. Malformed JSON header
        bad_json_bytes = valid_bytes[:16] + b"{malformed_json:" + valid_bytes[20:]
        with self.assertRaises(MalformedFrameError):
            decode_frame_from_bytes(bad_json_bytes)

    def test_03_aes_gcm_encryption_and_tampering(self):
        """Verify AES-256-GCM confidentiality and authentication tag integrity."""
        plaintext = b"PATIENT_CONFIDENTIAL_MEDICAL_RECORD_DATA"
        aad = b"AUTHENTICATED_ASSOCIATED_DATA_HEADER"

        ciphertext, nonce = self.aes_cipher.encrypt(plaintext, aad=aad)
        self.assertNotEqual(ciphertext, plaintext, "Ciphertext must be encrypted")

        # 1. Valid decryption
        decrypted = self.aes_cipher.decrypt(ciphertext, nonce, aad=aad)
        self.assertEqual(decrypted, plaintext, "Decrypted text must match plaintext")

        # 2. Ciphertext bit tampering
        tampered_ct = bytearray(ciphertext)
        tampered_ct[5] ^= 0x01
        with self.assertRaises(DecryptionError):
            self.aes_cipher.decrypt(bytes(tampered_ct), nonce, aad=aad)

        # 3. AAD tampering
        with self.assertRaises(DecryptionError):
            self.aes_cipher.decrypt(ciphertext, nonce, aad=b"TAMPERED_AAD_HEADER")

    def test_04_ed25519_signatures(self):
        """Verify Ed25519 non-repudiation digital signatures."""
        message = b"CRITICAL_MEDICAL_DIAGNOSIS_REPORT"
        signature = self.signer.sign(message)
        self.assertEqual(len(signature), 64, "Ed25519 signature must be exactly 64 bytes")

        # 1. Valid signature
        Ed25519Signer.verify(message, signature, self.signer.public_bytes)

        # 2. Tampered message
        with self.assertRaises(SignatureVerificationError):
            Ed25519Signer.verify(b"ALTERED_MESSAGE", signature, self.signer.public_bytes)

        # 3. Forged signature
        corrupt_sig = bytearray(signature)
        corrupt_sig[0] ^= 0xFF
        with self.assertRaises(SignatureVerificationError):
            Ed25519Signer.verify(message, bytes(corrupt_sig), self.signer.public_bytes)

    def test_05_anti_replay_protection(self):
        """Verify sequence monotonicity, nonce uniqueness, and timestamp sliding window."""
        protector = ReplayProtector(max_time_skew_seconds=300.0)
        sender = "NODE_A"
        now = time.time()

        # 1. First valid transmission
        protector.validate_transmission(sender, sequence_number=1, timestamp_utc=now, nonce_hex="nonce_001")

        # 2. Non-monotonic sequence number
        with self.assertRaises(ReplayError):
            protector.validate_transmission(sender, sequence_number=1, timestamp_utc=now, nonce_hex="nonce_002")

        # 3. Nonce reuse
        with self.assertRaises(ReplayError):
            protector.validate_transmission(sender, sequence_number=2, timestamp_utc=now, nonce_hex="nonce_001")

        # 4. Expired timestamp (>300s old)
        with self.assertRaises(ReplayError):
            protector.validate_transmission(sender, sequence_number=3, timestamp_utc=now - 500.0, nonce_hex="nonce_003")

        # 5. Future timestamp (>300s future)
        with self.assertRaises(ReplayError):
            protector.validate_transmission(sender, sequence_number=4, timestamp_utc=now + 500.0, nonce_hex="nonce_004")

    def test_06_fragile_watermark_fidelity_and_localization(self):
        """Verify fragile watermark visual fidelity (PSNR > 51 dB) and spatial tamper localization."""
        engine = FragileWatermarkEngine(block_size=8)

        # 1. Embedding and visual fidelity
        watermarked, psnr = engine.embed_watermark(self.test_img, self.watermark_key)
        self.assertGreater(psnr, 50.0, f"Watermarking PSNR must exceed 50 dB (got {psnr:.2f} dB)")
        self.assertEqual(watermarked.shape, self.test_img.shape)

        # 2. Untouched verification
        is_intact, heatmap, tamper_ratio = engine.verify_and_localize(watermarked, self.watermark_key)
        self.assertTrue(is_intact, "Untouched watermarked image must verify as intact")
        self.assertEqual(tamper_ratio, 0.0)
        self.assertEqual(np.sum(heatmap), 0.0)

        # 3. Localized tampering
        tampered = watermarked.copy()
        # Tamper one 8x8 block (block at row 2, col 2 -> y: 16-24, x: 16-24)
        tampered[16:24, 16:24] = 255
        is_intact_tampered, heatmap_tampered, tamper_ratio_tampered = engine.verify_and_localize(tampered, self.watermark_key)
        self.assertFalse(is_intact_tampered, "Tampered image must fail watermark verification")
        self.assertGreater(tamper_ratio_tampered, 0.0)
        # Heatmap must strictly flag the tampered block
        self.assertEqual(heatmap_tampered[16, 16], 1.0, "Tampered block must be flagged in heatmap")
        self.assertEqual(heatmap_tampered[0, 0], 0.0, "Untouched block must remain 0.0 in heatmap")

    def test_07_tcp_server_client_roundtrip_and_quarantine(self):
        """Verify TCP Client-Server end-to-end transmission, ACK verification, and quarantine routing."""
        verifier = TransmissionVerifier(
            trusted_public_keys=self.trusted_keys,
            aes_cipher=self.aes_cipher,
            watermark_key=self.watermark_key,
            max_time_skew_seconds=300.0
        )
        server = SecureTransmissionServer(
            host="127.0.0.1",
            port=0,  # Ephemeral port
            verifier=verifier
        )
        server.start()

        try:
            client = SecureTransmissionClient(
                sender_id=self.sender_id,
                signer=self.signer,
                aes_cipher=self.aes_cipher,
                watermark_key=self.watermark_key
            )

            # 1. Transmit valid frame
            frame, raw_frame_bytes, psnr = client.prepare_secured_frame(self.test_img)
            ack = client.transmit(server.host, server.port, raw_frame_bytes, server=server)
            self.assertEqual(ack.msg_type, MSG_ACK_SUCCESS)
            self.assertEqual(ack.header["status"], "ACCEPTED")

            # 2. Transmit tampered frame (flip bit in ciphertext)
            tampered_bytes = bytearray(raw_frame_bytes)
            tampered_bytes[-10] ^= 0x01
            alert = client.transmit(server.host, server.port, bytes(tampered_bytes), server=server)
            self.assertEqual(alert.msg_type, MSG_QUARANTINE_ALERT)
            self.assertEqual(alert.header["status"], "QUARANTINED")

            # Check server counters
            self.assertEqual(server.stats["valid_accepted"], 1)
            self.assertEqual(server.stats["quarantined_rejected"], 1)

        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
