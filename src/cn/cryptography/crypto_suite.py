"""
Cryptographic Suite for MIP-SEC-v1.0.
Implements:
- AES-256-GCM authenticated encryption with 12-byte IV and 16-byte authentication tag.
- Ed25519 asymmetric digital signatures for sender non-repudiation.
- Anti-replay defense with 64-bit monotonic sequences and 300s timestamp acceptance window.
- SHA-256 payload integrity digest.
"""

from typing import Tuple, Dict, Any, Optional, Set
import os
import time
import hashlib
import base64

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature, InvalidTag


class CryptoError(Exception):
    """Base exception for cryptographic operations."""
    pass


class DecryptionError(CryptoError):
    """Raised when AES-GCM tag verification or decryption fails."""
    pass


class SignatureVerificationError(CryptoError):
    """Raised when Ed25519 signature is invalid or forged."""
    pass


class ReplayError(CryptoError):
    """Raised when replay attack or invalid timestamp is detected."""
    pass


def compute_sha256(data: bytes) -> str:
    """Compute hexadecimal SHA-256 digest of input bytes."""
    return hashlib.sha256(data).hexdigest()


class AESGCMCipher:
    """
    AES-256-GCM Authenticated Encryption & Decryption.
    Provides confidentiality, integrity, and authenticity via AEAD.
    """
    def __init__(self, key: Optional[bytes] = None):
        """Initialize with 32-byte (256-bit) key or generate secure random key."""
        if key is None:
            self.key = AESGCM.generate_key(bit_length=256)
        else:
            if len(key) != 32:
                raise ValueError(f"AES-256 key must be exactly 32 bytes (got {len(key)})")
            self.key = key
        self.cipher = AESGCM(self.key)

    def encrypt(self, plaintext: bytes, aad: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """
        Encrypt plaintext with a fresh 12-byte random IV.
        Returns: (ciphertext_with_tag, nonce)
        Note: AESGCM automatically appends the 16-byte authentication tag.
        """
        nonce = os.urandom(12)
        ciphertext = self.cipher.encrypt(nonce, plaintext, aad)
        return ciphertext, nonce

    def decrypt(self, ciphertext: bytes, nonce: bytes, aad: Optional[bytes] = None) -> bytes:
        """
        Decrypt and verify authentication tag against optional Associated Data (AAD).
        Raises DecryptionError if payload or AAD has been tampered with.
        """
        if len(nonce) != 12:
            raise DecryptionError(f"Invalid nonce length: expected 12 bytes, got {len(nonce)}")
        try:
            return self.cipher.decrypt(nonce, ciphertext, aad)
        except InvalidTag as e:
            raise DecryptionError("AES-256-GCM authentication tag verification failed. Payload modified.") from e
        except Exception as e:
            raise DecryptionError(f"Decryption failed: {e}") from e


class Ed25519Signer:
    """
    Ed25519 Asymmetric Digital Signature Engine.
    Provides sender authentication and non-repudiation.
    """
    def __init__(self, private_key: Optional[ed25519.Ed25519PrivateKey] = None):
        if private_key is None:
            self.private_key = ed25519.Ed25519PrivateKey.generate()
        else:
            self.private_key = private_key
        self.public_key = self.private_key.public_key()

    @property
    def public_bytes(self) -> bytes:
        """Get 32-byte raw Ed25519 public key."""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw
        )

    @property
    def public_key_hex(self) -> str:
        return self.public_bytes.hex()

    def sign(self, message: bytes) -> bytes:
        """Generate 64-byte Ed25519 signature over message bytes."""
        return self.private_key.sign(message)

    @staticmethod
    def verify(message: bytes, signature: bytes, public_key_bytes: bytes):
        """
        Verify Ed25519 signature against message and public key bytes.
        Raises SignatureVerificationError if signature is invalid.
        """
        try:
            pub_key = ed25519.Ed25519PublicKey.from_public_bytes(public_key_bytes)
            pub_key.verify(signature, message)
        except InvalidSignature as e:
            raise SignatureVerificationError("Ed25519 digital signature verification failed. Untrusted sender.") from e
        except Exception as e:
            raise SignatureVerificationError(f"Public key or signature validation error: {e}") from e


class ReplayProtector:
    """
    Stateful Anti-Replay Defense.
    Enforces:
    - 300-second timestamp window (|now - ts| <= 300s) to block ancient or future frames.
    - Monotonically increasing sequence numbers per sender ID.
    - Nonce uniqueness cache to prevent duplicate retransmissions.
    """
    def __init__(self, max_time_skew_seconds: float = 300.0, max_cache_size: int = 10000):
        self.max_time_skew = max_time_skew_seconds
        self.max_cache_size = max_cache_size
        self.last_seq_per_sender: Dict[str, int] = {}
        self.seen_nonces: Set[str] = set()

    def validate_transmission(
        self,
        sender_id: str,
        sequence_number: int,
        timestamp_utc: float,
        nonce_hex: str
    ):
        """
        Validate sequence number, timestamp, and nonce.
        Raises ReplayError if replay attack or expired timestamp detected.
        """
        now = time.time()

        # 1. Check timestamp freshness
        skew = abs(now - timestamp_utc)
        if skew > self.max_time_skew:
            if timestamp_utc < now:
                raise ReplayError(f"Transmission timestamp expired: age {skew:.1f}s exceeds limit {self.max_time_skew}s")
            else:
                raise ReplayError(f"Transmission timestamp from the future: skew {skew:.1f}s exceeds limit {self.max_time_skew}s")

        # 2. Check nonce reuse
        if nonce_hex in self.seen_nonces:
            raise ReplayError(f"Nonce reuse detected: nonce {nonce_hex} has already been processed.")

        # 3. Check sequence number monotonicity
        last_seq = self.last_seq_per_sender.get(sender_id, -1)
        if sequence_number <= last_seq:
            raise ReplayError(
                f"Non-monotonic sequence number for sender '{sender_id}': got {sequence_number}, last was {last_seq}"
            )

        # Update state
        self.last_seq_per_sender[sender_id] = sequence_number
        self.seen_nonces.add(nonce_hex)

        # Evict old nonces if cache grows too large
        if len(self.seen_nonces) > self.max_cache_size:
            # Drop oldest 20%
            self.seen_nonces = set(list(self.seen_nonces)[int(self.max_cache_size * 0.2):])
