"""Tests for GGUF header inspection and fallback parser hardening."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
from gguf import LlamaFileType

from songe.models.gguf import GGUFInfo, _from_header, read_gguf


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)


def _pack_kv_u32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", 4, val)


def _pack_kv_bool(key: str, val: bool) -> bytes:
    return _pack_str(key) + struct.pack("<I?", 7, val)


def _pack_kv_array(key: str, inner_type: int, payload: bytes, count: int) -> bytes:
    return _pack_str(key) + struct.pack("<IIQ", 9, inner_type, count) + payload


def _build_gguf(
    *,
    version: int = 3,
    kvs: list[bytes] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
) -> bytes:
    kvs = kvs or []
    tensors = tensors or []
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", version, len(tensors), len(kvs))
    for kv in kvs:
        out += kv
    for name, dims, qtype, offset in tensors:
        out += _pack_str(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", qtype, offset)
    return bytes(out)


def test_read_gguf_falls_back_to_header_for_newer_quantization_type(tmp_path: Path):
    data = _build_gguf(
        kvs=[
            _pack_kv_str("general.architecture", "qwen4exp"),
            _pack_kv_u32("general.file_type", 41),
            _pack_kv_u32("qwen4exp.pooling_type", 1),
            _pack_kv_array("tokenizer.ggml.tokens", 8, _pack_str("a") + _pack_str("b"), 2),
            _pack_kv_array("tokenizer.ggml.scores", 6, struct.pack("<2f", 1.0, 2.0), 2),
        ],
        tensors=[("test.weight", (32, 32), 42, 0)],
    )
    path = tmp_path / "flash.gguf"
    path.write_bytes(data)

    info = read_gguf(path)
    assert info == GGUFInfo(
        architecture="qwen4exp",
        quantization=info.quantization,
        parameters=1024,
        file_type=41,
        embedding=True,
    )
    assert info.quantization in {"Q2_0", "type 41"}


@pytest.mark.parametrize("bad_version", [0, 1, 4, 99])
def test_from_header_rejects_unsupported_gguf_version(tmp_path: Path, bad_version: int):
    path = tmp_path / f"v{bad_version}.gguf"
    path.write_bytes(
        _build_gguf(
            version=bad_version,
            kvs=[
                _pack_kv_str("general.architecture", "llama"),
                _pack_kv_u32("general.file_type", 1),
            ],
        )
    )
    with pytest.raises(ValueError, match="Unsupported GGUF version"):
        _from_header(path, LlamaFileType)


def test_from_header_rejects_truncated_header_and_oversized_string(tmp_path: Path):
    trunc = tmp_path / "trunc.gguf"
    trunc.write_bytes(b"GGUF\x03\x00\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="Truncated GGUF"):
        _from_header(trunc, LlamaFileType)

    # Claims a string of 10_000_000 bytes inside a tiny file: must fail fast with ValueError.
    huge_str = tmp_path / "huge_str.gguf"
    huge_str.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 10_000_000))
    with pytest.raises(ValueError, match="Truncated GGUF"):
        _from_header(huge_str, LlamaFileType)


def test_from_header_rejects_truncated_scalar_array_seek_past_eof(tmp_path: Path):
    # Scalar float32 array claims 10_000 elements (40_000 bytes) but payload has 0 bytes.
    data = _build_gguf(
        kvs=[
            _pack_kv_str("general.architecture", "llama"),
            _pack_kv_u32("general.file_type", 1),
            _pack_kv_array("big.array", 6, b"", 10_000),
        ]
    )
    path = tmp_path / "trunc_array.gguf"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Truncated GGUF"):
        _from_header(path, LlamaFileType)


def test_from_header_rejects_unknown_value_types_with_value_error(tmp_path: Path):
    bad_kv = _pack_str("bad.key") + struct.pack("<I", 99)
    path = tmp_path / "bad_type.gguf"
    path.write_bytes(_build_gguf(kvs=[bad_kv]))
    with pytest.raises(ValueError, match="Unknown GGUF value type"):
        _from_header(path, LlamaFileType)

    bad_arr = _pack_kv_array("bad.arr", 99, b"", 1)
    path2 = tmp_path / "bad_arr_type.gguf"
    path2.write_bytes(_build_gguf(kvs=[bad_arr]))
    with pytest.raises(ValueError, match="Unknown GGUF value type"):
        _from_header(path2, LlamaFileType)


def test_from_header_rejects_excessive_array_nesting_and_huge_tensor_dims(tmp_path: Path):
    # Deeply nested array (depth > 8): 16 nested arrays of 1 element each.
    nested = _pack_str("deep") + struct.pack("<I", 9)
    for _ in range(16):
        nested += struct.pack("<IQ", 9, 1)
    nested += struct.pack("<IQ", 4, 0)
    path = tmp_path / "nested.gguf"
    path.write_bytes(_build_gguf(kvs=[nested]))
    with pytest.raises(ValueError, match="nesting"):
        _from_header(path, LlamaFileType)

    # Tensor claiming 1 << 30 dimensions in a tiny file: must raise ValueError immediately.
    raw = bytearray(
        _build_gguf(
            kvs=[
                _pack_kv_str("general.architecture", "llama"),
                _pack_kv_u32("general.file_type", 1),
            ]
        )
    )
    # Patch tensor count to 1 and append a tensor header with huge n_dims.
    raw[8:16] = struct.pack("<Q", 1)
    raw += _pack_str("w") + struct.pack("<I", 10_000_000)
    path2 = tmp_path / "huge_dims.gguf"
    path2.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Truncated GGUF"):
        _from_header(path2, LlamaFileType)


def test_from_header_validates_architecture_and_file_type_types(tmp_path: Path):
    bad_arch = tmp_path / "bad_arch.gguf"
    bad_arch.write_bytes(
        _build_gguf(
            kvs=[
                _pack_kv_u32("general.architecture", 123),
                _pack_kv_u32("general.file_type", 1),
            ]
        )
    )
    with pytest.raises(ValueError, match="general.architecture"):
        _from_header(bad_arch, LlamaFileType)

    bool_ft = tmp_path / "bool_ft.gguf"
    bool_ft.write_bytes(
        _build_gguf(
            kvs=[
                _pack_kv_str("general.architecture", "llama"),
                _pack_kv_bool("general.file_type", True),
            ]
        )
    )
    with pytest.raises(ValueError, match="general.file_type"):
        _from_header(bool_ft, LlamaFileType)


def test_read_gguf_cache_invalidates_when_file_replaced_with_same_size_and_mtime(tmp_path: Path):
    f1 = tmp_path / "a.gguf"
    f2 = tmp_path / "b.gguf"
    f1.write_bytes(
        _build_gguf(
            kvs=[
                _pack_kv_str("general.architecture", "aaaa"),
                _pack_kv_u32("general.file_type", 1),
            ],
            tensors=[("w", (4, 4), 42, 0)],
        )
    )
    f2.write_bytes(
        _build_gguf(
            kvs=[
                _pack_kv_str("general.architecture", "bbbb"),
                _pack_kv_u32("general.file_type", 1),
            ],
            tensors=[("w", (4, 4), 42, 0)],
        )
    )
    assert f1.stat().st_size == f2.stat().st_size
    mtime_ns = f1.stat().st_mtime_ns
    assert read_gguf(f1).architecture == "aaaa"

    os.replace(f2, f1)
    os.utime(f1, ns=(mtime_ns, mtime_ns))
    assert read_gguf(f1).architecture == "bbbb"
