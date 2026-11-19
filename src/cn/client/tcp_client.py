"""
Secure MIP-SEC-v1.0 TCP Transmission Client.
Performs:
1. Fragile 8x8 LSB-HMAC watermark embedding (PSNR > 51 dB).
2. Metadata header construction with sequence counter and UTC timestamp.
3. AES-256-GCM payload encryption with AAD binding.
4. Ed25519 digital signing over canonical header + ciphertext.
5. MIP-SEC-v1.0 binary framing and TCP transmission.
"""

from typing import Dict, Any, Tuple, Optional
import time
import socket
import numpy as np

from src.cn.protocol.framing import (
    MSG_IMAGE_TRANSMISSION,
    MIPFrame,
    encode_frame,
    decode_frame_from_stream
)
from src.cn.cryptography.crypto_suite import (
    AESGCMCipher,
    Ed25519Signer,
    compute_sha256
)
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine
from src.cn.verification.verifier import get_canonical_header_bytes


class SecureTransmissionClient:
    """
    Client for preparing, securing, and transmitting medical radiographs.
    """
    def __init__(
        self,
        sender_id: str,
        signer: Ed25519Signer,
        aes_cipher: AESGCMCipher,
        watermark_key: bytes
    ):
        self.sender_id = sender_id
        self.signer = signer
        self.aes_cipher = aes_cipher
        self.watermark_key = watermark_key
        self.watermark_engine = FragileWatermarkEngine(block_size=8)
        self.sequence_number = 0

    def prepare_secured_frame(
        self,
        image_np: np.ndarray,
        extra_metadata: Optional[Dict[str, Any]] = None,
        tamper_with_pixels: bool = False
    ) -> Tuple[MIPFrame, bytes, float]:
        """
        Embed watermark, encrypt, sign, and frame radiograph.
        Returns:
            (MIPFrame, raw_frame_bytes, embedding_psnr_db)
        """
        self.sequence_number += 1
        now = time.time()

        # 1. Embed fragile 8x8 LSB-HMAC watermark
        watermarked_img, psnr_db = self.watermark_engine.embed_watermark(image_np, self.watermark_key)

        # Optional simulated tampering prior to encryption (if testing pixel modification)
        if tamper_with_pixels:
            # Modify a 16x16 patch
            h, w = watermarked_img.shape
            cy, cx = h // 2, w // 2
            watermarked_img[cy:cy+16, cx:cx+16] = 255

        pixel_bytes = watermarked_img.tobytes()
        payload_sha256 = compute_sha256(pixel_bytes)

        # 2. Build header dictionary (excluding signature)
        header = {
            "sender_id": self.sender_id,
            "sequence_number": self.sequence_number,
            "timestamp_utc": now,
            "image_shape": list(image_np.shape),
            "payload_sha256": payload_sha256,
            "watermark_psnr_db": round(psnr_db, 2)
        }
        if extra_metadata:
            header.update(extra_metadata)

        # 3. AES-256-GCM Encryption with AAD
        # Note: nonce is set in header before encryption so it forms part of canonical AAD
        raw_nonce = self.aes_cipher.encrypt(b"dummy")[1]  # generate clean 12-byte nonce
        header["nonce"] = raw_nonce.hex()

        canonical_aad = get_canonical_header_bytes(header)
        ciphertext = self.aes_cipher.cipher.encrypt(raw_nonce, pixel_bytes, canonical_aad)

        # 4. Ed25519 Digital Signature over (canonical_header + ciphertext)
        signature_target = canonical_aad + ciphertext
        sig_bytes = self.signer.sign(signature_target)
        header["signature"] = sig_bytes.hex()

        # 5. Encode MIP-SEC-v1.0 Frame
        raw_frame = encode_frame(
            msg_type=MSG_IMAGE_TRANSMISSION,
            header=header,
            payload=ciphertext
        )

        frame = MIPFrame(
            magic=b"MIPS",
            version=0x0100,
            msg_type=MSG_IMAGE_TRANSMISSION,
            header=header,
            payload=ciphertext
        )

        return frame, raw_frame, psnr_db

    def transmit(
        self,
        host: str = "127.0.0.1",
        port: int = 9999,
        raw_frame: bytes = b"",
        timeout: float = 10.0,
        server: Optional[Any] = None
    ) -> MIPFrame:
        """
        Send frame to server and receive acknowledgement frame.
        If server instance is provided, dispatches in-memory without OS socket overhead.
        """
        if server is not None:
            return server.process_frame(raw_frame, "127.0.0.1")

        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall(raw_frame)
            response_frame = decode_frame_from_stream(sock)
            return response_frame
