# pureini

CloudINI-compatible point-cloud compression for Python. The codec is the C++
library [Cloudini](https://github.com/facontidavide/cloudini). This package adds
a Python API and cleans up clouds before they are encoded.

- Reads CloudINI V2 to V7 payloads.
- Writes the V5 format by default, with V3, V4 and V6 output available through
  `EncodingInfo.version`. V6 files are smaller, but need a reader that knows V6:
  a pureini after 0.10, or the C++ library from 1.4 on.
- Supports no second-stage compression, LZ4, and Zstandard.
- Needs only NumPy. One wheel per platform fits every Python version.

```python
import pureini

info = pureini.EncodingInfo(
    width=1,
    height=1,
    point_step=4,
    fields=[
        pureini.PointField(
            name="x",
            offset=0,
            type=pureini.FieldType.FLOAT32,
            resolution=0.001,
        )
    ],
)

encoded = pureini.PointcloudEncoder(info).encode(b"\0\0\0\0")
decoded, decoded_info = pureini.PointcloudDecoder().decode(encoded)
```

The public API is deliberately limited to `PointField`, `EncodingInfo`,
`FieldType`, `EncodingOptions`, `CompressionOption`, `PointcloudEncoder`, and
`PointcloudDecoder`.

`encode` can also clean up the cloud. This removes invalid XYZ returns, stably
sorts the points by a field, and returns the updated layout together with the
payload:

```python
encoded, output_point_count, did_filter_invalid_xyz = pureini.PointcloudEncoder(info).encode(
    cloud_data,
    drop_invalid=True,
    sort_field="line",
    return_metadata=True,
)
```

`return_metadata=True` opts into the tuple result. Without it, `encode` returns
bytes directly even when preprocessing is enabled. `output_point_count` is
`None` when preprocessing leaves the input layout unchanged. `point_step`
never changes, and transformed clouds are one row high.

Lossy fields store NaN for infinite values and for values too large for the
resolution. V6 clouds that start with at least three lossy FLOAT32 fields keep
them in every FLOAT32 field. A 64-bit integer field with a step of exactly -2^63
can raise an error.

Source point data is little-endian by default. Pass `is_bigendian=True` for
clouds with big-endian fields. Encoding and decoding release the GIL.

Add it to a project with `uv add pureini`.

## Distribution

Releases have wheels for Linux (glibc 2.28 or musl 1.2, or newer) and macOS on
x86-64 and ARM, and for Windows on x86-64. Building the source distribution needs
a C++20 compiler and network access, because CMake downloads Cloudini, LZ4 and
Zstandard.

## Updating Cloudini

Change the version and the checksum in `CMakeLists.txt` and run the tests.

## Benchmarking

Benchmark a wheel:

```shell
uv build --package pureini --out-dir dist
uv run --isolated --no-project --with dist/pureini-0.8.0-*.whl \
  python pureini/benchmarks/benchmark_matrix.py
```

The matrix uses warmed median timings for structured and random integers,
lossy and lossless XYZ, LZ4, Zstandard, and mixed LiDAR fields. Adjust
`--points`, `--iterations`, and `--warmups` for the target machine.
