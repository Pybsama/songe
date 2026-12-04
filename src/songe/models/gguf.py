"""Read GGUF metadata using the official memory-mapped reader, never weights."""

import math
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GGUFInfo:
    architecture: str
    quantization: str
    parameters: int
    file_type: int
    embedding: bool = False


_CACHE: dict = {}
_LOCK = threading.Lock()
_SUPPORTED_VERSIONS = (2, 3)
_MAX_ARRAY_DEPTH = 8


def read_gguf(path: Path) -> GGUFInfo:
    """Parsing a GGUF walks every metadata array (tokenizers hold ~10^5
    entries), so results are cached per file identity; a changed file is
    read again."""
    stat = Path(path).stat()
    key = (
        str(Path(path).resolve()),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
    )
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = _read_gguf(path)
        return _CACHE[key]


def _read_gguf(path: Path) -> GGUFInfo:
    try:
        from gguf import GGUFReader, LlamaFileType
    except ImportError as exc:
        raise RuntimeError(
            "GGUF inspection requires the gguf dependency; reinstall songe"
        ) from exc
    try:
        reader = GGUFReader(path, mode="r")
    except ValueError as exc:
        if "GGMLQuantizationType" not in str(exc):
            raise
        # A tensor type newer than the installed gguf package (Q2_0 in
        # Unsloth's and Strata's Qwen3.8-Flash-Next files): its reader stops
        # there, the header is still plain GGUF.
        return _from_header(path, LlamaFileType)
    architecture = reader.get_field("general.architecture")
    file_type = reader.get_field("general.file_type")
    if architecture is None or file_type is None:
        raise ValueError(
            f"GGUF lacks general.architecture or general.file_type: {path}"
        )
    raw_arch = architecture.contents()
    raw_file_type = file_type.contents()
    if not isinstance(raw_arch, str) or not raw_arch:
        raise ValueError(f"GGUF lacks valid general.architecture: {path}")
    if isinstance(raw_file_type, bool) or not isinstance(raw_file_type, int):
        raise ValueError(f"GGUF lacks valid general.file_type: {path}")
    value = int(raw_file_type)
    parameters = sum(int(t.n_elements) for t in reader.tensors)
    pooling = reader.get_field(f"{raw_arch}.pooling_type")
    return GGUFInfo(
        raw_arch, _file_type_name(value, LlamaFileType), parameters, value,
        bool(pooling and pooling.contents()),
    )


def _file_type_name(value, names):
    try:
        return names(value).name.removeprefix("MOSTLY_").removeprefix("ALL_")
    except ValueError:
        return f"type {value}"  # newer than the installed gguf package


# GGUF value types: struct format of each scalar; 8 = string, 9 = array.
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _from_header(path, names):
    """GGUFInfo from the header alone (metadata and tensor shapes)."""
    with open(path, "rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size

        def remaining():
            return file_size - handle.tell()

        def read_exact(size):
            if size < 0 or size > remaining():
                raise ValueError(f"Truncated GGUF header: {path}")
            chunk = handle.read(size)
            if len(chunk) != size:
                raise ValueError(f"Truncated GGUF header: {path}")
            return chunk

        def read(fmt):
            return struct.unpack("<" + fmt, read_exact(struct.calcsize("<" + fmt)))

        def text():
            return read_exact(read("Q")[0]).decode("utf-8", "replace")

        def value(kind, depth=0):
            if kind == 8:
                return text()
            if kind == 9:
                if depth >= _MAX_ARRAY_DEPTH:
                    raise ValueError(f"Excessive GGUF array nesting: {path}")
                inner, count = read("IQ")
                if inner in _SCALARS:
                    skip = struct.calcsize("<" + _SCALARS[inner]) * count
                    if skip > remaining():
                        raise ValueError(f"Truncated GGUF header: {path}")
                    handle.seek(skip, 1)
                elif inner in (8, 9):
                    min_bytes = 8 if inner == 8 else 12
                    if count * min_bytes > remaining():
                        raise ValueError(f"Truncated GGUF header: {path}")
                    for _ in range(count):
                        value(inner, depth + 1)
                else:
                    raise ValueError(f"Unknown GGUF value type {inner}: {path}")
                return None
            if kind not in _SCALARS:
                raise ValueError(f"Unknown GGUF value type {kind}: {path}")
            return read(_SCALARS[kind])[0]

        if handle.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, tensors, fields = read("IQQ")
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version}: {path}")
        if fields * 12 > remaining():
            raise ValueError(f"Truncated GGUF header: {path}")
        metadata = {}
        for _ in range(fields):
            key = text()
            metadata[key] = value(read("I")[0])
        if tensors * 24 > remaining():
            raise ValueError(f"Truncated GGUF header: {path}")
        parameters = 0
        for _ in range(tensors):
            text()
            dimensions = read("I")[0]
            if dimensions * 8 > remaining():
                raise ValueError(f"Truncated GGUF header: {path}")
            parameters += math.prod(read(f"{dimensions}Q"))
            read("IQ")  # type, offset
    architecture, file_type = metadata.get("general.architecture"), metadata.get("general.file_type")
    if not isinstance(architecture, str) or not architecture:
        raise ValueError(f"GGUF lacks valid general.architecture: {path}")
    if isinstance(file_type, bool) or not isinstance(file_type, int):
        raise ValueError(f"GGUF lacks valid general.file_type: {path}")
    return GGUFInfo(
        architecture, _file_type_name(file_type, names), parameters, file_type,
        bool(metadata.get(f"{architecture}.pooling_type")),
    )
