"""KV-cache storage formats and their footprint (baseline spec, Section 5; Phase 2 plan, Section 4, item 5).

Integer formats follow KIVI: group-wise scale and zero-point metadata, and a
window of the most recent tokens kept at full precision. FP8 (E4M3) stores one
byte per element with a per-tensor or per-head scale, whose metadata is
negligible, and no full-precision window; reading it costs one scale
multiplication per element.

`KV_FORMATS` holds the formats of the Phase 0 and 1 sweeps; `ALL_KV_FORMATS` adds FP8.
"""

from dataclasses import dataclass

FULL_PRECISION_BYTES = 2  # BF16


@dataclass(frozen=True)
class KVFormat:
    name: str
    bits: int
    group_size: int | None = None  # None: no per-group metadata (unquantized)
    metadata_bits_per_group: int = 32  # 16-bit scale + 16-bit zero-point
    residual_tokens: int = 0  # most recent tokens kept at BF16 (KIVI's R)
    dequant_ops_per_elem: int = 0  # x = q * s + z: one multiply, one add

    @property
    def is_quantized(self) -> bool:
        """Stored below BF16 precision (and so dequantized when read)."""
        return self.bits < 8 * FULL_PRECISION_BYTES

    @property
    def effective_bits(self) -> float:
        """Stored bits per element including metadata: b + 32 / G."""
        if self.group_size is None:
            return float(self.bits)
        return self.bits + self.metadata_bits_per_group / self.group_size

    def quantized_tokens(self, context: int) -> int:
        """Tokens stored in the quantized format; the rest are in the full-precision window."""
        if not self.is_quantized:
            return 0
        return max(0, context - self.residual_tokens)

    def bytes_written_per_elem(self, context: int) -> float:
        """Bytes written per cached element of the token a decode step appends.

        An unquantized format writes the element once. A quantized format writes it to
        the full-precision window, and once the context exceeds the window one older
        token per step leaves the window and is written in the quantized format
        (amortized: its effective bits, including group metadata).
        """
        if not self.is_quantized:
            return self.bits / 8
        if self.residual_tokens == 0:  # no full-precision window: written once, quantized
            return self.effective_bits / 8
        return FULL_PRECISION_BYTES + (self.effective_bits / 8 if self.quantized_tokens(context) > 0 else 0.0)

    def footprint_bytes(self, kv_elems_per_token: int, context: int) -> float:
        """KV-cache bytes for one request at the given context length."""
        if not self.is_quantized:
            return kv_elems_per_token * context * self.bits / 8
        quantized = self.quantized_tokens(context)
        full = context - quantized
        return kv_elems_per_token * (
            full * FULL_PRECISION_BYTES + quantized * self.effective_bits / 8
        )


BF16 = KVFormat(name="BF16", bits=16)
INT8 = KVFormat(name="INT8", bits=8, group_size=32, residual_tokens=128, dequant_ops_per_elem=2)
INT4 = KVFormat(name="INT4", bits=4, group_size=32, residual_tokens=128, dequant_ops_per_elem=2)
INT2_KIVI = KVFormat(
    name="INT2-KIVI", bits=2, group_size=32, residual_tokens=128, dequant_ops_per_elem=2
)

FP8 = KVFormat(name="FP8", bits=8, dequant_ops_per_elem=1)  # E4M3 with a per-tensor or per-head scale

KV_FORMATS = {f.name: f for f in (BF16, INT8, INT4, INT2_KIVI)}  # Phases 0 and 1; analyses iterate over it
ALL_KV_FORMATS = {**KV_FORMATS, FP8.name: FP8}
