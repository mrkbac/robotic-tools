"""Every expression in Foxglove's FoxQL reference, with the result its text gives.

The results are written by hand from https://docs.foxglove.dev/docs/visualization/foxql
(2026-12-31), and the same as in Digitalis. A list has the values that a path selects.
"""

from __future__ import annotations

import array
import math
from typing import Any

import pytest
from ros_parser.message_path import MessagePathError, parse_message_path

OBJECTS = [
    {"width": 10, "height": 20},
    {"width": 15, "height": 30},
    {"width": 20, "height": 40},
    {"width": 25, "height": 50},
]
COLORS = [
    {"r": 10, "g": 20, "b": 100},
    {"r": 15, "g": 30, "b": 50},
    {"r": 20, "g": 40, "b": 20},
    {"r": 25, "g": 50, "b": 70},
    {"r": 30, "g": 60, "b": 90},
]
BOOK = {
    "stats": {"pages": 210, "author": 'Tommy "Two Gun" Simon'},
    "readers": [
        {"id": 4, "name": "Dana", "isCurrentlyReading": True},
        {"id": 5, "name": "Ethan", "isCurrentlyReading": False},
        {"id": 6, "name": "Frank", "isCurrentlyReading": False},
    ],
}
MESSAGE = {
    "total": 4,
    "objects": OBJECTS,
    "colors": COLORS,
    "numbers": [3, 5, 7, 9, 10],
    "matrix": [[1, 2], [3, 4]],
    "statuses": ["ready", "ok"],
    "position": [3, 4, 12],
    "x": [10, 13, 12, 20],
    "y": [0, 0, 1, 1],
    "distance": [0, 1, 2, 4],
    "empty": [],
    "one": [5],
    "nan": [1, math.nan, 3],
    "mixed": [1, "a"],
    "big": memoryview(array.array("q", [9007199254740993, 9007199254740995])),
    "unsigned": memoryview(array.array("Q", [5, 3])),
    "int64": 9007199254740993,
    "int32": 7,
    "half": 0.5,
    "neg": -7.5,
    "zero": 0,
    "text": "Low Battery",
    "num_text": "7.5",
    "bad_text": "7 rpm",
    "hex": "0xff",
    "nothing": None,
    "yes": True,
    "no": False,
    "status": "ready",
    "speed": 3,
    "degrees": -30,
    "vector": {"x": 3, "y": 4},
    "vector3": {"x": 2, "y": 3, "z": 6},
    "orientation": {"x": 0, "y": 0, "z": math.sqrt(0.5), "w": math.sqrt(0.5)},
    "xyzw": [0, 0, 1, 0],
    "wxyz": [0, 0, 0, 1],
    "euler": {"roll": 0, "pitch": 0, "yaw": 0},
    "path": "C:\\data",
    "sensor.name": 8,
    "sensor`name": 9,
    "-offset": 10,
    "length": 11,
    "items": [{"error.code": 42, "v": 1}, {"error.code": 1, "v": 2}, {"v": 3}],
}


def _values(source: str, message: dict[str, Any]) -> list[Any]:
    """The values of a path, as a list also for a single one."""
    path = parse_message_path(source)
    try:
        result = path.apply(message)
    except MessagePathError:  # The reason why there is no value
        return []
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


EXPRESSIONS: list[tuple[str, list[Any]]] = [
    # Topics and fields
    ("/t.total", [4]),
    ("/t.`sensor.name`", [8]),
    ("/t.`sensor``name`", [9]),
    ("`-camera`.`-offset`", [10]),
    ("/-camera.total", [4]),
    ('"/t"."sensor.name"', [8]),
    ("/t.objects[1].width", [15]),
    ("/t.objects[-1].width", [25]),
    ("/t.matrix[0][1]", [2]),
    ("/t.matrix[:][0]", [1, 3]),
    # Slices
    ("/t.colors[1:2].b", [50, 20]),
    ("/t.numbers[-2:-1]", [9, 10]),
    ("/t.numbers[:-2]", [3, 5, 7, 9]),
    ("/t.numbers[-2:]", [9, 10]),
    ("/t.colors[1:3].r", [15, 20, 25]),
    ("/t.colors[:].g", [20, 30, 40, 50, 60]),
    ("/t.statuses.length()", [2]),
    ("/t.statuses[:].length()", [5, 2]),
    ("array(/t.statuses[:]).length()", [2]),
    ("array(/t.numbers[:]{>100}).length()", [0]),
    ("array(/t.nothing)", []),
    ("array(/t.missing)", []),
    ("array(/t.total).length()", [1]),
    ("array(/t.numbers[:] * 100).max()", [1000]),
    ("norm(array(/t.position[0:1]))", [5]),
    # Numeric literals
    ("/t.zero + 255", [255]),
    ("/t.zero + 0xFF", [255]),
    ("/t.zero + 0b1111_1111", [255]),
    ("/t.zero + 0O377", [255]),
    ("/t.zero + 1_000_000", [1000000]),
    ("/t.zero + 2.5E+3", [2500]),
    ("/t.zero + .5", [0.5]),
    ("0xFF", [255]),
    ("42", [42]),
    ("42.5", [42.5]),
    ("`42`.total", [4]),
    # Array literals
    ("[1, 2, 3].length()", [3]),
    ("[1, 2, 3,].length()", [3]),
    ("[].length()", [0]),
    ('["ready", true, null, [1, 2]].length()', [4]),
    ("norm([3, 4])", [5]),
    # Arithmetic
    ("2 * 4", [8]),
    ("/t.speed * 3.6", [3 * 3.6]),
    ("1 - /t.half", [0.5]),
    ("(/t.numbers[0] + 1) / 2", [2]),
    ("/t.degrees % 360", [330]),
    ("30 % -360", [-330]),
    ("/t.neg.abs() - /t.speed", [4.5]),
    ("-2 ** /t.speed", [-8]),
    ("2 ** 3 ** 2", [512]),
    ("-(/t.numbers[0])", [-3]),
    ("- /t.numbers[0]", [-3]),
    ("/t.int64 + 1", [9007199254740994]),
    ("/t.int64 + /t.int32", [9007199254741000]),
    ("/t.missing + 1", []),
    ("/t.x[1:] - /t.x[:-2]", [3, -1, 8]),
    ("(/t.x[1:] - /t.x[:-2]).abs()", [3, 1, 8]),
    ("hypot(/t.x[1:] - /t.x[:-2], /t.y[1:] - /t.y[:-2])", [3, math.sqrt(2), 8]),
    ("/t.x[1:] - /t.x[:]", []),
    # Equality
    ('/t.status == "ready"', [True]),
    ("/t.status == 'ready'", [True]),
    ('"ready" != /t.status', [False]),
    ("/t.speed - /t.total != 0", [True]),
    ("/t.status == 7", []),
    ("/t.yes == 1", []),
    ('/t.total == "4"', []),
    ("/t.int64 == 9007199254740992.0", [False]),
    ("/t.num_text.float() == 7.5", [True]),
    ("/t.bad_text.float() == 7.5", []),
    # Null
    ("/t.nothing == null", [True]),
    ("/t.missing == null", [True]),
    ("/t.total != null", [True]),
    ("/t.zero != null", [True]),
    ("/t.empty != null", [True]),
    ("/t.numbers != null", [True]),
    ("null != /t.numbers[0]", [True]),
    ("NULL == /t.numbers[9]", [True]),
    ("/t.numbers[9:9] == null", [True]),
    ("/t != null", [True]),
    ("/t.numbers[3:] != null", [True, True]),
    ("/t.neg.abs() == null", [False]),
    ("/t.bad_text.float() == null", [True]),
    ("null == null", [True]),
    ("null != false", [True]),
    ("5 > null", []),
    ("/t.total >= null", []),
    ("not /t.total >= null", []),
    ("/t.items[:]{`error.code`!=null}.v", [1, 2]),
    ("/t.items[:]{`error.code`>null}.v", []),
    # Ordered comparisons
    ("/t.speed > /t.total", [False]),
    ("/t.neg.abs() >= 5", [True]),
    ('/t.status < "z"', [True]),
    ("/t.status > 5", []),
    ("/t.nan[1] < 5", []),
    # Boolean expressions
    ('/t.yes == true and (/t.status == "ready" or /t.status == "running")', [True]),
    ('not (/t.status == "ready" or /t.status == "running")', [False]),
    ("not /t.missing == 1", []),
    ("/t.missing == 1 and /t.total == 5", [False]),
    ("/t.total == 5 and /t.missing == 1", [False]),
    ("/t.missing == 1 or /t.total == 4", [True]),
    ("/t.missing == 1 and /t.total == 4", []),
    ("/t.missing == 1 or /t.total == 5", []),
    # Filters
    ("/t{total>3}.speed", [3]),
    ("/t{total == 4}.speed", [3]),
    ("/t{total==5}.speed", []),
    ('/t{total=="4"}.speed', []),
    ('/t{total!="5"}.speed', []),
    ("/t{yes==1}.speed", []),
    ("/t{yes!=0}.speed", []),
    ("/t{yes==true}.speed", [3]),
    ("/t{num_text==7.5}.speed", []),
    ("/t{numbers==3}.speed", []),
    ("/t{numbers!=null}.speed", [3]),
    ("/t.items[:]{`error.code`==42}.v", [1]),
    ('/t.items[:]{"error.code"==42}.v', [1]),
    ("/t.numbers[:]{ >= 9 }", [9, 10]),
    ("/t.numbers[:]{>=9}", [9, 10]),
    ("/t.numbers[:]{>0x8}", [9, 10]),
    ("/t.numbers[:]{>=9}{<1e1}", [9]),
    (r"""/t{path=="C:\\data"}.speed""", [3]),
    # Scalar functions
    ("/t.neg.abs()", [7.5]),
    ("/t.neg.@abs()", [7.5]),
    ("/t.neg.@abs", [7.5]),
    ("/t.neg.ceil()", [-7]),
    ("/t.neg.trunc()", [-7]),
    ("/t.neg.negative()", [7.5]),
    ("/t.neg.sign()", [-1]),
    ("/t.total.sqrt()", [2]),
    ("/t.speed.mul(2).add(1).sub(3).div(2)", [2]),
    ("/t.length", [11]),
    ("abs(/t.speed - /t.total)", [1]),
    ("mul(/t.speed, 3.6)", [3 * 3.6]),
    ("sub(/t.speed, /t.total)", [-1]),
    ("/t.speed.sub(/t.total)", [-1]),
    ("atan2(/t.total, 0).degrees()", [90]),
    ("degrees(ypr(/t.orientation).yaw)", [pytest.approx(90)]),
    ("hypot(/t.vector.x, /t.vector.y)", [5]),
    ("hypot(/t.vector3.x, /t.vector3.y, /t.vector3.z)", [7]),
    ("hypot(/t.vector.x, /t.missing)", []),
    ("atan2(/t.status, 1)", []),
    # Casts
    ("int(7.5)", [7]),
    ('int("7.5")', []),
    ('int("18446744073709551615")', [18446744073709551615]),
    ('int("-0x10")', [-16]),
    ("/t.hex.int()", [255]),
    ("/t.neg.int()", [-7]),
    ("/t.yes.int()", [1]),
    ('float("7.5e2")', [750]),
    ('float(" 7.5 ")', [7.5]),
    ('float("-Infinity")', [-math.inf]),
    ('float("1e999")', []),
    ("/t.bad_text.float()", []),
    ("/t.no.float()", [0]),
    ("string(null)", [""]),
    ("/t.neg.string()", ["-7.5"]),
    ("/t.yes.string()", ["true"]),
    ("/t.missing.string()", []),
    ('bool("TRUE")', [True]),
    ("bool(0)", [False]),
    ('bool("1")', [True]),
    ("bool(2)", []),
    ("not bool(/t.no)", [True]),
    ("not bool(/t.missing)", []),
    # Strings
    ('concat("Status: ", /t.status)', ["Status: ready"]),
    ('concat(/t.status.upper(), " ready")', ["READY ready"]),
    ('concat("stand", "by")', ["standby"]),
    ('concat("a", /t.total)', []),
    ('concat("a", /t.missing)', []),
    ("/t.status.upper().length()", [5]),
    ('upper("Straße")', ["STRASSE"]),
    ('"ΟΣ".lower()', ["ος"]),
    ('"🤖".length()', [1]),
    ('"e\\u0301".length()', [2]),
    ('"".length()', [0]),
    # Arrays
    ("array(/t.x.diff()).length()", [3]),
    ("/t.x.diff()[0]", [3]),
    ("/t.x.diff()[:]", [3, -1, 8]),
    ("/t.x.cumsum()[:]", [10, 23, 35, 55]),
    ("/t.x.gradient()[:]", [3, 1, 3.5, 8]),
    ("/t.x.gradient(0.5)[:]", [6, 2, 7, 16]),
    ("/t.x.gradient(/t.distance)[0]", [3]),
    ("/t.x.gradient(/t.distance)[-1]", [4]),
    ("gradient(/t.x, 0.5)[0]", [6]),
    ("/t.x.gradient(-1)", []),
    ("/t.one.gradient()", []),
    ("/t.empty.diff().length()", [0]),
    ("/t.one.diff().length()", [0]),
    ("/t.x.sum()", [55]),
    ("/t.x.mean()", [13.75]),
    ("/t.x.min()", [10]),
    ("/t.x.max()", [20]),
    ("/t.x.argmin()", [0]),
    ("/t.x.argmax()", [3]),
    ("sum(array(/t.x[1:]))", [45]),
    ("/t.empty.sum()", [0]),
    ("/t.empty.mean()", []),
    ("/t.empty.argmax()", []),
    ("/t.mixed.sum()", []),
    ("/t.nan.max()", [math.nan]),
    ("/t.nan.argmax()", []),
    ("/t.big.diff()[0]", [2]),
    ("/t.big.sum()", [18014398509481988]),
    ("/t.unsigned.diff()[0]", [-2]),
    # Predicates
    ('/t.text.contains("Battery")', [True]),
    ('/t.text.contains("battery")', [False]),
    ('/t.text.lower().contains("low battery")', [True]),
    ('/t.statuses.contains("ready")', [True]),
    ('/t.statuses.contains("read")', [False]),
    ("/t.numbers.contains(7)", [True]),
    ('/t.empty.contains("x")', [False]),
    ('/t.missing.contains("x")', []),
    ('/t.total.contains("x")', []),
    ('/t.text.starts_with("Low")', [True]),
    ('/t.text.ends_with("")', [True]),
    ('/t.total.starts_with("4")', []),
    # Vectors and rotations
    ("/t.vector.norm()", [5]),
    ("/t.numbers.norm()", [math.sqrt(264)]),
    ("/t.orientation.rpy().yaw", [pytest.approx(math.pi / 2)]),
    ("/t.orientation.rpy().yaw.degrees()", [pytest.approx(90)]),
    ("/t.euler.quat().w", [1]),
    ("/t.euler.quat().ypr().yaw", [0]),
    ("[0, 0, 0, 1].quat_xyzw().w", [1]),
    ("/t.xyzw.quat_xyzw().z", [1]),
    ("/t.wxyz.quat_wxyz().z", [1]),
    ("/t.numbers.quat_xyzw()", []),
]


@pytest.mark.parametrize(("source", "expected"), EXPRESSIONS, ids=[e[0] for e in EXPRESSIONS])
def test_foxql_expression(source: str, expected: list[Any]) -> None:
    result = _values(source, MESSAGE)

    assert len(result) == len(expected)
    for value, expected_value in zip(result, expected, strict=True):
        is_float = isinstance(value, float) and isinstance(expected_value, (int, float))
        assert value == (pytest.approx(expected_value, nan_ok=True) if is_float else expected_value)
    assert [type(value) is bool for value in result] == [type(value) is bool for value in expected]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/b.readers[:]{isCurrentlyReading==true}.name", ["Dana"]),
        ("/b.readers[:]{id==5}{isCurrentlyReading==false}.name", ["Ethan"]),
        (
            """/b{stats.author=='Tommy "Two Gun" Simon'}.readers[:].name""",
            ["Dana", "Ethan", "Frank"],
        ),
        (
            r"""/b{stats.author=="Tommy \"Two Gun\" Simon"}.readers[:].name""",
            ["Dana", "Ethan", "Frank"],
        ),
    ],
)
def test_foxql_filter_of_book(source: str, expected: list[str]) -> None:
    assert _values(source, BOOK) == expected
