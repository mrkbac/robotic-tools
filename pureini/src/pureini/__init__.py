"""Point cloud compression with the Cloudini C++ library."""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import weakref
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

__all__ = [
    "CompressionOption",
    "EncodingInfo",
    "EncodingOptions",
    "FieldType",
    "PointField",
    "PointcloudDecoder",
    "PointcloudEncoder",
]


class FieldType(IntEnum):
    UNKNOWN = 0
    INT8 = 1
    UINT8 = 2
    INT16 = 3
    UINT16 = 4
    INT32 = 5
    UINT32 = 6
    FLOAT32 = 7
    FLOAT64 = 8
    INT64 = 9
    UINT64 = 10


class EncodingOptions(IntEnum):
    NONE = 0
    LOSSY = 1
    LOSSLESS = 2


class CompressionOption(IntEnum):
    NONE = 0
    LZ4 = 1
    ZSTD = 2


@dataclass
class PointField:
    name: str
    offset: int = 0
    type: FieldType = FieldType.FLOAT32
    resolution: float | None = None


@dataclass
class EncodingInfo:
    fields: list[PointField] = field(default_factory=list)
    width: int = 0
    height: int = 1
    point_step: int = 0
    encoding_opt: EncodingOptions = EncodingOptions.LOSSY
    compression_opt: CompressionOption = CompressionOption.ZSTD
    version: int = 5
    encoding_config: str = ""

    def __post_init__(self) -> None:
        self.fields = list(self.fields or ())


_DTYPES = {
    FieldType.INT8: "i1",
    FieldType.UINT8: "u1",
    FieldType.INT16: "i2",
    FieldType.UINT16: "u2",
    FieldType.INT32: "i4",
    FieldType.UINT32: "u4",
    FieldType.FLOAT32: "f4",
    FieldType.FLOAT64: "f8",
    FieldType.INT64: "i8",
    FieldType.UINT64: "u8",
}
# Cloudini multiplies by the inverse of the resolution, as a float32.
_MIN_RESOLUTION = 2.0**-128
_INT64_MIN = np.iinfo(np.int64).min

if sys.implementation.name != "cpython":  # pragma: no cover
    # `decode` writes into a bytes object, which PyPy copies.
    raise ImportError("pureini needs CPython")

_LIBRARY_NAME = "cloudini_c.dll" if sys.platform == "win32" else "cloudini_c.so"
# An editable install has it in another folder than this file.
_library_paths = [Path(folder, _LIBRARY_NAME) for folder in __path__]
_library = ctypes.CDLL(str(next(path for path in _library_paths if path.exists())))
_library.pureini_text.restype = ctypes.c_char_p
_library.pureini_create_encoder.restype = ctypes.c_void_p
_library.pureini_free_encoder.argtypes = [ctypes.c_void_p]
_library.pureini_encode.restype = ctypes.c_void_p
_library.pureini_encode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
_library.pureini_read_header.restype = ctypes.c_bool
_library.pureini_read_header.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_library.pureini_decode.restype = ctypes.c_bool
_library.pureini_decode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_size_t,
]


def _error() -> RuntimeError:
    return RuntimeError(_library.pureini_text().decode(errors="replace"))


def _info_to_yaml(info: EncodingInfo) -> str:
    lines = [
        f"version: {info.version}",
        f"width: {info.width}",
        f"height: {info.height}",
        f"point_step: {info.point_step}",
        f"encoding_opt: {EncodingOptions(info.encoding_opt).name}",
        f"compression_opt: {CompressionOption(info.compression_opt).name}",
    ]
    if info.encoding_config:
        lines.append(f"encoding_config: {info.encoding_config}")
    lines.append("fields:")
    for point_field in info.fields:
        resolution = point_field.resolution
        lines += [
            f"  - name: {point_field.name}",
            f"    offset: {point_field.offset}",
            f"    type: {FieldType(point_field.type).name}",
            f"    resolution: {'null' if resolution is None else resolution}",
        ]
    return "\n".join(lines) + "\n"


def _yaml_to_info(yaml: str) -> EncodingInfo:
    info: dict[str, str] = {}
    fields: list[dict[str, str]] = []
    entry = info
    for line in yaml.split("\n"):
        key, _, value = line.lstrip(" -").partition(": ")
        if key == "name":
            entry = {}
            fields.append(entry)
        entry[key] = value
    return EncodingInfo(
        fields=[
            PointField(
                entry["name"],
                int(entry["offset"]),
                FieldType[entry["type"]],
                None if entry["resolution"] == "null" else float(entry["resolution"]),
            )
            for entry in fields
        ],
        width=int(info["width"]),
        height=int(info["height"]),
        point_step=int(info["point_step"]),
        encoding_opt=EncodingOptions[info["encoding_opt"]],
        compression_opt=CompressionOption[info["compression_opt"]],
        version=int(info["version"]),
        encoding_config=info.get("encoding_config", ""),
    )


def _column(points: np.ndarray, point_field: PointField) -> np.ndarray:
    """The values of a field, as a view of the points."""
    dtype = np.dtype(_DTYPES[point_field.type])
    end = point_field.offset + dtype.itemsize
    return points[:, point_field.offset : end].view(dtype)[:, 0]


def _float_limits(info: EncodingInfo) -> list[tuple[PointField, float]]:
    """The lossy fields and the largest value that Cloudini can store in each."""
    if info.encoding_opt != EncodingOptions.LOSSY:
        return []
    leading = 0
    for point_field in info.fields:
        if point_field.type != FieldType.FLOAT32 or point_field.resolution is None:
            break
        leading += 1
    # V6 keeps larger FLOAT32 values if at least 3 of these fields lead. Older versions store a
    # leading group of 3 or 4 in 32 bits. The others have 64 bits, also for a difference of values.
    keeps_float32 = info.version == 6 and leading >= 3
    group = leading if leading in {3, 4} else 0
    return [
        (point_field, point_field.resolution * 2.0 ** (31 if index < group else 62) * (1 - 2**-23))
        for index, point_field in enumerate(info.fields)
        if point_field.resolution is not None
        and (
            point_field.type == FieldType.FLOAT64
            or (point_field.type == FieldType.FLOAT32 and not keeps_float32)
        )
    ]


class PointcloudEncoder:
    """Encodes the clouds of a stream. V6 learns from each cloud what suits the next ones."""

    def __init__(self, info: EncodingInfo) -> None:
        self._info = deepcopy(info)
        self._lock = threading.Lock()

    @cached_property
    def _encoder(self) -> int:
        """Created by the first `encode`, because `preprocess` also takes layouts it rejects."""
        info = self._info
        if info.version not in range(3, 7):
            raise RuntimeError(f"Cannot write CloudINI version {info.version}: choose 3 to 6")
        if info.point_step == 0:
            raise RuntimeError("point_step cannot be 0")
        for point_field in info.fields:
            resolution = point_field.resolution
            if resolution is not None and not _MIN_RESOLUTION < resolution < math.inf:
                raise RuntimeError(
                    f"Field '{point_field.name}' has a resolution that is too small or not a number"
                )
        encoder = _library.pureini_create_encoder(_info_to_yaml(info).encode())
        if not encoder:
            raise _error()
        self._header_yaml = _library.pureini_text().decode()
        header = _yaml_to_info(self._header_yaml)
        # Not at exit, when a daemon thread can still be encoding.
        weakref.finalize(self, _library.pureini_free_encoder, encoder).atexit = False
        names = [point_field.name for point_field in info.fields]
        if (
            names != [point_field.name for point_field in header.fields]
            or info.encoding_config != header.encoding_config
        ):
            raise RuntimeError(
                f"The CloudINI header cannot hold {names} or '{info.encoding_config}'"
            )
        return encoder

    @property
    def info(self) -> EncodingInfo:
        """A copy, because the layout of an encoder cannot change."""
        return deepcopy(self._info)

    @property
    def header(self) -> bytes:
        with self._lock:
            _ = self._encoder
        return f"CLOUDINI_V{self._info.version:02}\n{self._header_yaml}\0".encode()

    @overload
    def encode(
        self,
        cloud_data: ReadableBuffer,
        *,
        drop_invalid: bool = False,
        sort_field: str | None = None,
        is_bigendian: bool = False,
        return_metadata: Literal[False] = False,
    ) -> bytes: ...
    @overload
    def encode(
        self,
        cloud_data: ReadableBuffer,
        *,
        drop_invalid: bool = False,
        sort_field: str | None = None,
        is_bigendian: bool = False,
        return_metadata: Literal[True],
    ) -> tuple[bytes, int | None, bool]: ...
    def encode(
        self,
        cloud_data: ReadableBuffer,
        *,
        drop_invalid: bool = False,
        sort_field: str | None = None,
        is_bigendian: bool = False,
        return_metadata: bool = False,
    ) -> bytes | tuple[bytes, int | None, bool]:
        """Encode a cloud, cleaned up like `preprocess` does.

        With `return_metadata`, also return the new point count, or None if the points are
        the same, and whether invalid points were looked for.
        """
        with self._lock:
            encoder = self._encoder
        points, count, did_filter = self._prepare(
            cloud_data, drop_invalid=drop_invalid, sort_field=sort_field, is_bigendian=is_bigendian
        )
        points = self._replace_large_floats(points)
        width, height = (self._info.width, self._info.height) if count is None else (len(points), 1)
        size = ctypes.c_size_t()
        with self._lock:
            pointer = _library.pureini_encode(
                encoder, width, height, points.ctypes.data, points.nbytes, size
            )
            if not pointer:
                raise _error()
            encoded = ctypes.string_at(pointer, size.value)
        self._check_minimum_steps(points, encoded)
        return (encoded, count, did_filter) if return_metadata else encoded

    def preprocess(
        self,
        cloud_data: ReadableBuffer,
        *,
        drop_invalid: bool = True,
        sort_field: str | None = "line",
        is_bigendian: bool = False,
    ) -> tuple[bytes, int | None, bool]:
        """Drop points without a finite position or at the origin, and sort by a field.

        Return the little-endian points, their count, or None if they are the same, and whether
        invalid points were looked for.
        """
        points, count, did_filter = self._prepare(
            cloud_data, drop_invalid=drop_invalid, sort_field=sort_field, is_bigendian=is_bigendian
        )
        if count is None and not is_bigendian:
            return bytes(cloud_data), None, did_filter
        return points.tobytes(), len(points), did_filter

    def _prepare(
        self,
        cloud_data: ReadableBuffer,
        *,
        drop_invalid: bool,
        sort_field: str | None,
        is_bigendian: bool,
    ) -> tuple[np.ndarray, int | None, bool]:
        """The points as rows of bytes, and what `encode` returns as metadata."""
        info = self._info
        count = info.width * info.height
        view = memoryview(cloud_data)
        if view.nbytes != count * info.point_step:
            raise RuntimeError(
                f"The cloud has {view.nbytes} bytes, but its point count, "
                f"width * height, is {count} with {info.point_step} bytes each"
            )
        points = np.ndarray((count, info.point_step), np.uint8, view)
        if is_bigendian:
            points = points.copy()
            for point_field in info.fields:
                _column(points, point_field).byteswap(inplace=True)

        fields = {point_field.name: point_field for point_field in reversed(info.fields)}
        did_filter = drop_invalid and {"x", "y", "z"} <= fields.keys()
        order = np.arange(count)
        if did_filter:
            x, y, z = (_column(points, fields[name]) for name in "xyz")
            is_valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            is_valid &= (x != 0) | (y != 0) | (z != 0)
            order = np.flatnonzero(is_valid)
        is_sorted = sort_field in fields and len(order) > 1
        if is_sorted:
            keys = _column(points, fields[sort_field])
            order = order[np.argsort(keys[order], kind="stable")]
        if len(order) == count and not is_sorted:
            return points, None, did_filter
        return points.take(order, axis=0), len(order), did_filter

    def _replace_large_floats(self, points: np.ndarray) -> np.ndarray:
        """Cloudini stores a wrong number for these, also in the points after them: write NaN."""
        output = points
        for point_field, limit in _float_limits(self._info):
            is_too_large = np.abs(_column(points, point_field)) > limit
            if is_too_large.any():
                if output is points:
                    output = points.copy()
                _column(output, point_field)[is_too_large] = math.nan
        return output

    def _check_minimum_steps(self, points: np.ndarray, encoded: bytes) -> None:
        """Cloudini has no code for a step of -2^63, so it can write a cloud that it cannot read."""
        for point_field in self._info.fields:
            if point_field.type not in {FieldType.INT64, FieldType.UINT64}:
                continue
            values = _column(points, point_field).view(np.int64)
            if (values == _INT64_MIN).any() or (np.diff(values) == _INT64_MIN).any():
                try:
                    PointcloudDecoder().decode(encoded)
                except RuntimeError as error:
                    raise RuntimeError(
                        f"CloudINI cannot represent a step of -2^63 in field '{point_field.name}'"
                    ) from error


class PointcloudDecoder:
    def decode(self, data: ReadableBuffer) -> tuple[bytes, EncodingInfo]:
        encoded = np.frombuffer(memoryview(data), np.uint8)
        if not _library.pureini_read_header(encoded.ctypes.data, encoded.nbytes):
            raise _error()
        try:
            info = _yaml_to_info(_library.pureini_text().decode())
            # New bytes that nothing else refers to yet, so the library can write into them.
            cloud = bytes(info.width * info.height * info.point_step)
        except (KeyError, ValueError, OverflowError, MemoryError) as error:
            raise RuntimeError(f"Invalid CloudINI header: {error!r}") from error
        if not _library.pureini_decode(encoded.ctypes.data, encoded.nbytes, cloud, len(cloud)):
            raise _error()
        return cloud, info
