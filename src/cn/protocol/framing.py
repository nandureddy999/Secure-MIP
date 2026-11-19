"""
MIP-SEC-v1.0 Framed TCP Transmission Protocol.
Defines:
- Robust length-prefixed binary framing:
  [MAGIC (4B)][VERSION (2B)][MSG_TYPE (2B)][PAYLOAD_LEN (4B)][HEADER_JSON_LEN (4B)][HEADER_JSON][PAYLOAD]
- Chunk fragmentation and partial read recovery.
- Strict wire validation and exception taxonomy.
"""

from typing import Dict, Any, Tuple, Optional
import struct
import json
import socket
from dataclasses import dataclass

# Framing Constants
PROTOCOL_MAGIC = b"MIPS"
PROTOCOL_VERSION = 0x0100  # v1.0
FIXED_HEADER_FORMAT = "!4sHHII"
FIXED_HEADER_SIZE = struct.calcsize(FIXED_HEADER_FORMAT)  # 16 bytes

# Message Types
MSG_IMAGE_TRANSMISSION = 0x0001
MSG_ACK_SUCCESS = 0x0002
MSG_QUARANTINE_ALERT = 0x0003
MSG_HEARTBEAT = 0x0004


class FrameError(Exception):
    """Base exception for framing and protocol violations."""
    pass


class InvalidMagicError(FrameError):
    """Raised when frame magic does not match MIP-SEC-v1.0 specification."""
    pass


class MalformedFrameError(FrameError):
    """Raised when framing dimensions or JSON metadata are malformed."""
    pass


class TruncatedFrameError(FrameError):
    """Raised when connection drops before complete frame is received."""
    pass


@dataclass
class MIPFrame:
    """Represents a fully parsed MIP-SEC-v1.0 frame."""
    magic: bytes
    version: int
    msg_type: int
    header: Dict[str, Any]
    payload: bytes

    @property
    def payload_length(self) -> int:
        return len(self.payload)

    @property
    def header_length(self) -> int:
        return len(json.dumps(self.header).encode("utf-8"))


def encode_frame(
    msg_type: int,
    header: Dict[str, Any],
    payload: bytes = b""
) -> bytes:
    """
    Encode header dictionary and binary payload into a MIP-SEC-v1.0 frame.
    Format:
    [MAGIC (4B)][VERSION (2B)][MSG_TYPE (2B)][PAYLOAD_LEN (4B)][HEADER_JSON_LEN (4B)][HEADER_JSON][PAYLOAD]
    """
    header_json_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_len = len(header_json_bytes)
    payload_len = len(payload)

    fixed_header = struct.pack(
        FIXED_HEADER_FORMAT,
        PROTOCOL_MAGIC,
        PROTOCOL_VERSION,
        msg_type,
        payload_len,
        header_len
    )

    return fixed_header + header_json_bytes + payload


def read_exact(sock: socket.socket, num_bytes: int) -> bytes:
    """
    Read exactly `num_bytes` from socket stream, handling TCP fragmentation.
    Raises TruncatedFrameError on premature EOF.
    """
    buffer = bytearray()
    while len(buffer) < num_bytes:
        remaining = num_bytes - len(buffer)
        chunk = sock.recv(min(remaining, 65536))
        if not chunk:
            if len(buffer) == 0:
                raise EOFError("Socket closed by remote peer.")
            raise TruncatedFrameError(
                f"Connection terminated prematurely. Expected {num_bytes} bytes, received {len(buffer)} bytes."
            )
        buffer.extend(chunk)
    return bytes(buffer)


def decode_frame_from_stream(sock: socket.socket) -> MIPFrame:
    """
    Decode incoming MIP-SEC-v1.0 frame from an active socket stream.
    Validates MAGIC, VERSION, and extracts JSON metadata and payload.
    """
    # 1. Read fixed 16-byte framing header
    raw_header = read_exact(sock, FIXED_HEADER_SIZE)
    magic, version, msg_type, payload_len, header_len = struct.unpack(FIXED_HEADER_FORMAT, raw_header)

    # 2. Validate magic bytes
    if magic != PROTOCOL_MAGIC:
        raise InvalidMagicError(f"Invalid protocol magic: expected {PROTOCOL_MAGIC!r}, got {magic!r}")

    # 3. Validate protocol version
    if version != PROTOCOL_VERSION:
        raise MalformedFrameError(f"Unsupported protocol version: 0x{version:04X} (expected 0x{PROTOCOL_VERSION:04X})")

    # 4. Read header JSON
    raw_header_json = read_exact(sock, header_len)
    try:
        header_dict = json.loads(raw_header_json.decode("utf-8"))
    except Exception as e:
        raise MalformedFrameError(f"Failed to parse frame JSON header: {e}") from e

    # 5. Read payload
    payload_bytes = read_exact(sock, payload_len)

    return MIPFrame(
        magic=magic,
        version=version,
        msg_type=msg_type,
        header=header_dict,
        payload=payload_bytes
    )


def decode_frame_from_bytes(data: bytes) -> Tuple[MIPFrame, int]:
    """
    Parse a MIP-SEC-v1.0 frame from an in-memory byte buffer.
    Returns (MIPFrame, total_bytes_consumed).
    """
    if len(data) < FIXED_HEADER_SIZE:
        raise TruncatedFrameError(f"Buffer too short for fixed header ({len(data)} < {FIXED_HEADER_SIZE})")

    magic, version, msg_type, payload_len, header_len = struct.unpack(FIXED_HEADER_FORMAT, data[:FIXED_HEADER_SIZE])

    if magic != PROTOCOL_MAGIC:
        raise InvalidMagicError(f"Invalid protocol magic: {magic!r}")

    if version != PROTOCOL_VERSION:
        raise MalformedFrameError(f"Unsupported protocol version: 0x{version:04X}")

    total_expected = FIXED_HEADER_SIZE + header_len + payload_len
    if len(data) < total_expected:
        raise TruncatedFrameError(f"Incomplete frame buffer: expected {total_expected} bytes, got {len(data)}")

    header_start = FIXED_HEADER_SIZE
    header_end = header_start + header_len
    payload_end = header_end + payload_len

    raw_header_json = data[header_start:header_end]
    try:
        header_dict = json.loads(raw_header_json.decode("utf-8"))
    except Exception as e:
        raise MalformedFrameError(f"Malformed JSON in byte frame: {e}") from e

    payload = data[header_end:payload_end]

    frame = MIPFrame(
        magic=magic,
        version=version,
        msg_type=msg_type,
        header=header_dict,
        payload=payload
    )
    return frame, total_expected
