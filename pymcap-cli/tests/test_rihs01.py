"""Tests for pymcap_cli.rihs01."""

import pytest
from pymcap_cli.rihs01 import compute_rihs01

ACCEL = """\
Vector3 linear
Vector3 angular
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
"""

BYTE_MULTI_ARRAY = """\
MultiArrayLayout layout  # specification of data layout
byte[] data
================================================================================
MSG: std_msgs/MultiArrayLayout
MultiArrayDimension[] dim
uint32 data_offset
================================================================================
MSG: std_msgs/MultiArrayDimension
string label
uint32 size
uint32 stride
"""


@pytest.mark.parametrize(
    ("schema_name", "schema", "expected_hash"),
    [
        (
            "std_msgs/msg/Byte",
            "byte data\n",
            "RIHS01_41e1a3345f73fe93ede006da826a6ee274af23dd4653976ff249b0f44e3e798f",
        ),
        (
            "geometry_msgs/msg/Accel",
            ACCEL,
            "RIHS01_dc448243ded9b1fcbcca24aba0c22f013dae06c354ba2d849571c0a2a3f57ca0",
        ),
        (
            "std_msgs/msg/ByteMultiArray",
            BYTE_MULTI_ARRAY,
            "RIHS01_972fec7f50ab3c1d06783c228e79e8a9a509021708c511c059926261ada901d4",
        ),
    ],
)
def test_rihs01(schema_name: str, schema: str, expected_hash: str) -> None:
    assert compute_rihs01(schema_name, schema.encode()) == expected_hash
