"""
Computer Networks and Security (CN) Package.
MIP-SEC-v1.0 Protocol, AES-256-GCM, Ed25519, Fragile Watermarking, and Quarantine.
"""

from src.cn.protocol.framing import MIPFrame, encode_frame, decode_frame_from_stream, decode_frame_from_bytes
from src.cn.cryptography.crypto_suite import AESGCMCipher, Ed25519Signer, ReplayProtector, compute_sha256
from src.cn.watermark.fragile_lsb import FragileWatermarkEngine
from src.cn.quarantine.quarantine_manager import QuarantineManager
from src.cn.verification.verifier import TransmissionVerifier
from src.cn.client.tcp_client import SecureTransmissionClient
from src.cn.server.tcp_server import SecureTransmissionServer

__all__ = [
    "MIPFrame",
    "encode_frame",
    "decode_frame_from_stream",
    "decode_frame_from_bytes",
    "AESGCMCipher",
    "Ed25519Signer",
    "ReplayProtector",
    "compute_sha256",
    "FragileWatermarkEngine",
    "QuarantineManager",
    "TransmissionVerifier",
    "SecureTransmissionClient",
    "SecureTransmissionServer",
]
