"""
Fragile Spatial LSB-HMAC Watermarking and Tamper Heatmap Localization.
Implements:
- 8x8 non-overlapping spatial block partitioning.
- Upper 7-bit HMAC-SHA256 digest computation with coordinate binding.
- Bit-plane 0 LSB embedding achieving PSNR > 51 dB (imperceptible).
- Verification and spatial localization of tampering with exact block heatmap.
"""

from typing import Tuple, Dict, Any, Optional
import struct
import hmac
import hashlib
import numpy as np


class FragileWatermarkEngine:
    """
    Fragile 8x8 LSB-HMAC Watermarking Engine for Medical Radiographs.
    """
    def __init__(self, block_size: int = 8):
        self.block_size = block_size

    def embed_watermark(
        self,
        image: np.ndarray,
        secret_key: bytes
    ) -> Tuple[np.ndarray, float]:
        """
        Embed fragile LSB-HMAC watermark into grayscale image.
        Returns:
            (watermarked_image, psnr_db)
        """
        if image.ndim != 2:
            raise ValueError(f"Watermarking requires 2D grayscale image (got shape {image.shape})")
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        h, w = image.shape
        bs = self.block_size

        # Pad to multiple of block_size if necessary
        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        if pad_h > 0 or pad_w > 0:
            padded_img = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
        else:
            padded_img = image.copy()

        watermarked = padded_img.copy()
        n_blocks_y = watermarked.shape[0] // bs
        n_blocks_x = watermarked.shape[1] // bs

        for by in range(n_blocks_y):
            for bx in range(n_blocks_x):
                y0, y1 = by * bs, (by + 1) * bs
                x0, x1 = bx * bs, (bx + 1) * bs
                block = watermarked[y0:y1, x0:x1]

                # Zero out LSB (bit-plane 0) to get upper 7 bits
                block_upper = block & 0xFE

                # Compute HMAC-SHA256 over upper 7 bits + block coordinates
                coord_bytes = struct.pack("!II", by, bx)
                hmac_digest = hmac.new(
                    secret_key,
                    block_upper.tobytes() + coord_bytes,
                    hashlib.sha256
                ).digest()

                # Extract first 64 bits (8 bytes) for the 8x8 = 64 pixels
                digest_64bits = hmac_digest[:8]
                bits = []
                for b in digest_64bits:
                    for bit_idx in range(7, -1, -1):
                        bits.append((b >> bit_idx) & 0x01)

                bits_array = np.array(bits, dtype=np.uint8).reshape((bs, bs))

                # Embed watermark bit into bit 0
                watermarked[y0:y1, x0:x1] = block_upper | bits_array

        # Unpad if necessary
        if pad_h > 0 or pad_w > 0:
            watermarked = watermarked[:h, :w]

        # Compute PSNR
        mse = np.mean((image.astype(np.float64) - watermarked.astype(np.float64)) ** 2)
        psnr = 100.0 if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)

        return watermarked, float(psnr)

    def verify_and_localize(
        self,
        image: np.ndarray,
        secret_key: bytes
    ) -> Tuple[bool, np.ndarray, float]:
        """
        Verify fragile watermark integrity and generate spatial tamper localization heatmap.
        Returns:
            (is_intact, tamper_heatmap, tamper_ratio)
            - is_intact: True if 0 blocks tampered.
            - tamper_heatmap: (H, W) array with 1.0 for tampered pixels, 0.0 for intact.
            - tamper_ratio: fraction of blocks tampered (0.0 to 1.0).
        """
        if image.ndim != 2:
            raise ValueError(f"Verification requires 2D grayscale image (got shape {image.shape})")
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        h, w = image.shape
        bs = self.block_size

        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        if pad_h > 0 or pad_w > 0:
            padded_img = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
        else:
            padded_img = image

        n_blocks_y = padded_img.shape[0] // bs
        n_blocks_x = padded_img.shape[1] // bs
        total_blocks = n_blocks_y * n_blocks_x

        tamper_heatmap = np.zeros(padded_img.shape, dtype=np.float32)
        tampered_block_count = 0

        for by in range(n_blocks_y):
            for bx in range(n_blocks_x):
                y0, y1 = by * bs, (by + 1) * bs
                x0, x1 = bx * bs, (bx + 1) * bs
                block = padded_img[y0:y1, x0:x1]

                # Extract embedded LSBs
                embedded_bits = (block & 0x01).flatten()

                # Recompute expected HMAC from upper 7 bits
                block_upper = block & 0xFE
                coord_bytes = struct.pack("!II", by, bx)
                expected_hmac = hmac.new(
                    secret_key,
                    block_upper.tobytes() + coord_bytes,
                    hashlib.sha256
                ).digest()

                digest_64bits = expected_hmac[:8]
                expected_bits = []
                for b in digest_64bits:
                    for bit_idx in range(7, -1, -1):
                        expected_bits.append((b >> bit_idx) & 0x01)
                expected_bits = np.array(expected_bits, dtype=np.uint8)

                # Check if block has been altered
                if not np.array_equal(embedded_bits, expected_bits):
                    tamper_heatmap[y0:y1, x0:x1] = 1.0
                    tampered_block_count += 1

        if pad_h > 0 or pad_w > 0:
            tamper_heatmap = tamper_heatmap[:h, :w]

        tamper_ratio = tampered_block_count / float(total_blocks)
        is_intact = (tampered_block_count == 0)

        return is_intact, tamper_heatmap, float(tamper_ratio)
