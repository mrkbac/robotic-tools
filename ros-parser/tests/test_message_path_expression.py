"""Expressions in message paths, beyond the documented ones in ``test_foxql.py``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pytest
from ros_parser import parse_schema_to_definitions
from ros_parser.message_path import (
    NO_OUTPUT,
    LarkError,
    MessagePathError,
    MessagePathEvaluator,
    ValidationError,
    parse_message_path,
)

if TYPE_CHECKING:
    from ros_parser.models import MessageDefinition, Type

SCHEMA = b"""int32 count
uint64 total
float64 speed
float64[] ranges
int32[] numbers
string status
string[] names
bool enabled
geometry_msgs/Quaternion orientation
test_msgs/Item[] items
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: test_msgs/Item
int32 id
float64 score
float64[] values
"""


@pytest.fixture(scope="module")
def definitions() -> dict[str, MessageDefinition]:
    return parse_schema_to_definitions("test_msgs/msg/Sample", SCHEMA)


def _resolve(source: str, definitions: dict[str, MessageDefinition]) -> Type:
    root = definitions.get("test_msgs/msg/Sample") or definitions["test_msgs/Sample"]
    return parse_message_path(source).resolve_type(root, definitions)[0]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/t.count + 1", "int64"),
        ("/t.count / 2", "float64"),
        ("1 + (/t.count / 2).abs()", "float64"),
        ("/t.count + 1.5", "float64"),
        ("/t.count * $scale", "float64"),
        ("$scale", "float64"),
        ("$scale.abs()", "float64"),
        ("-/t.count", "int32"),
        ("/t.numbers[:] * 2", "int64[]"),
        ("/t.numbers * 2", "int64[]"),
        ("/t.numbers[1:1] * 2", "int64"),
        ("/t.numbers[$i:$i]", "int32"),
        ("not /t.numbers", "bool[]"),
        ("(not /t.numbers)[0]", "bool"),
        ("/t.numbers[:]", "int32[]"),
        ("/t.numbers[2:2]", "int32"),
        ("/t.ranges.diff()", "float64[]"),
        ("/t.numbers.diff()", "int64[]"),
        ("/t.numbers.argmax()", "int64"),
        ("/t.ranges.gradient(/t.numbers)", "float64[]"),
        ("/t.ranges[:].@max", "float64"),
        ("/t.ranges[:].@abs", "float64[]"),
        ("/t.status.upper().length()", "int64"),
        ("/t.names[:].length()", "int64[]"),
        ("/t.status.int()", "int64"),
        ("/t.names.contains($name)", "bool"),
        ("/t.ranges.quat_xyzw().w", "float64"),
        ("/t.orientation.ypr().yaw.degrees()", "float64"),
        ("/t.items[:].values[0]", "float64[]"),
        ("/t.items{id==1}.score", "float64[]"),
        ("/t.items{id==1}[0].score", "float64"),
        ("array(/t.items[:].score)", "float64[]"),
        ("array($scale)", "float64"),
        ("hypot(/t.speed, /t.count)", "float64"),
        ("atan2(/t.ranges[:], 1)", "float64[]"),
        ('concat(/t.status, "!")', "string"),
        ("/t.speed > /t.count", "bool"),
        ("/t.ranges[:] > 1", "bool[]"),
        ("not /t.enabled == true", "bool"),
        ("/t.enabled == true and /t.count > 1", "bool"),
        ("/t.unknown == null", "bool"),
        ("null != /t.ranges[:]", "bool[]"),
        ("/t.items{unknown==null}.id", "int32[]"),
        ("[1, 2.5]", "float64[]"),
        ("[]", "float64[]"),
        ('[1, "a"]', "float64"),
        ("/t.speed.derivative() * 3.6", "float64"),
        ("/t.speed.delta() > $limit", "bool"),
    ],
)
def test_resolve_type(
    source: str, expected: str, definitions: dict[str, MessageDefinition]
) -> None:
    assert str(_resolve(source, definitions)) == expected


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ("/t.status + 1", "needs a number"),
        ("-/t.status", "needs a number"),
        ("/t.status == 1", "Cannot compare 'string' with 'int64'"),
        ("/t.orientation == 1", "Cannot compare"),
        ("concat(/t.status, /t.count)", "needs a text"),
        ("/t.unknown + 1", "'unknown' not found"),
        ("/t.count.upper()", "'upper' cannot be applied"),
        ("/t.status.diff()", "'diff' cannot be applied"),
        ("/t{enabled==1}", "use true or false"),
        ('/t{count=="1"}', "number .* with the text"),
        ("/t.status{==1}", "text .* with the number"),
        ("/t.items[:]{id==1}[0]", "non-array"),
    ],
)
def test_resolve_type_invalid(
    source: str, match: str, definitions: dict[str, MessageDefinition]
) -> None:
    with pytest.raises(ValidationError, match=match):
        _resolve(source, definitions)


MESSAGE: dict[str, Any] = {
    "a": 2,
    "pairs": [{"v": 1}, {"w": 20}, {"v": 3, "w": 30}],
    "flags": [True, False],
    "sensor.name": 3,
    "b": 5,
    "big": 2**63,
    "negative": -4,
    "nan": math.nan,
    "inf": math.inf,
    "flag": True,
    "nothing": None,
    "text": "x",
    "list": [1, 2, 3],
    "gaps": [1, None, 3],
    "falling": [3, 2, 1],
    "jagged": [[1, 2], [3]],
    "infinite": [math.inf, 1],
    "huge": [1e308, 1e308],
    "infinities": [math.inf, -math.inf],
    "items": [{"v": 1, "w": [1, 2]}, {"w": [3, 4]}, {"v": 3, "w": [5]}],
    "not": 1,
    "a b": {"c`d": 7},
}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Calculations that leave the range of 64 bits, or have no number
        ("2 ** 64", 2**64),
        ("2 ** 65", 2.0**65),
        ("2 ** -1", 0.5),
        ("2 ** 5000", math.inf),
        ("-(2 ** 5000)", -math.inf),
        ("(-2.5) ** 1001", -math.inf),
        ("(-8) ** 0.5", math.nan),
        ("0 ** -1", math.inf),
        ("2 ** 64 ** 2", math.inf),
        ("(2 ** 64) ** 64", math.inf),
        ("2 ** (2 ** 11) / 1", math.inf),
        ("(/t.big ** 64) / 1", math.inf),
        ("-(/t.big ** 64) / 1", -math.inf),
        ("/t.a % 0", None),
        ("/t.a % 0.0", math.nan),
        ("/t.a / 0", math.inf),
        ("+/t.a", 2),
        ("-/t.text", None),
        ("/t.text + 1", None),
        ("/t.a.div(/t.negative)", -0.5),
        ("/t.a.add(/t.b, $c)", 17),
        ("/t.b.min(/t.a, 1)", 1),
        ("/t.nothing.abs()", None),
        ("/t.nothing.x", None),
        ("(/t.nothing + 1).x", None),
        # Integers beyond the range of a float
        ("(/t.big ** 64) > 0", True),
        ("(/t.big ** 64) and true", True),
        ("hypot(/t.big ** 64, 1)", math.inf),
        ("atan2(1, /t.big ** 64)", 0.0),
        ("min(/t.big ** 64, 1)", 1),
        ("argmin([2 ** 64 ** 2, 1])", 1),
        ("float(/t.big ** 64)", None),
        ("round(1e308, 2)", 1e308),
        ("round(1.5, 400)", 1.5),
        ("round(1, -324)", 0.0),
        # Gaps
        ("/t.pairs[:].v.@abs + /t.pairs[:].w.@abs", [33]),
        ("/t.pairs[:].v.@abs", [1, 3]),
        ("(/t.pairs[:].v * 1).@length", 2),
        ("(/t.pairs[:].v * 1).@max", 3),
        # Arguments of the older spelling
        ("/t.flags.@contains(true)", True),
        ("/t.flags.@contains(null)", None),
        ("/t.@product(`sensor.name`, 2)", 6),
        ("1 + (/t.a + 1).abs()", 4),
        # Comparisons
        ("/t.inf > 1", None),
        ("/t.nan == 1", False),
        ("/t.nan != 1", True),
        ("/t.nothing == 1", None),
        ("/t.a and /t.flag == true", True),
        ('not /t.text == "y"', True),
        ("not /t.text", None),
        # Selections
        ("/t.items[:].v * 2", [2, 6]),
        ("/t.items[:].v.@max", 3),
        ("/t.items[:].w[0]", [1, 3, 5]),
        ("/t.items[:].w[:]", [1, 2, 3, 4, 5]),
        ("/t.items[:].w[1]", [2, 4]),
        ("/t.items[:].v == null", [False, True, False]),
        ("(/t.list[:] * 2){>2}", [4, 6]),
        ("(/t.list * 2)[0]", 2),
        ("/t.gaps * 2", [2, None, 6]),
        ("/t.gaps[:].string()", ["1", "", "3"]),
        ("/t.jagged[:].length()", [2, 1]),
        ("[/t.a, /t.b].max()", 5),
        ("[/t.a, /t.missing]", None),
        ("hypot(/t.list[:], /t.jagged[0][:])", None),
        ("array(/t.items[:].missing)", None),
        ("array(/t.list[:].upper())", None),
        ("/t.list[:].@upper", None),
        ("/t.list[:].@upper.@length", None),
        ("/t.list[0:0]", 1),
        ("/t.list[:0]", 1),
        ("/t.list[$i:$i]", 2),
        # Names
        ("/t.`a b`.`c``d`", 7),
        ("/t{`a b`.`c``d`==7}.a", 2),
        ("/t{not == 1}.a", 2),
        ("/t{not a == 1 and b == 5}.a", 2),
        ("/t{a == 1 || b == 5}.a", 2),
        ("/t{missing == 1 or b == 5}.a", 2),
        ("/t{missing == 1 and b == 5}.a", None),
        ("/t{a == -0x2 or a == +002}.a", 2),
        ("/t{text in [1, $x]}.a", 2),
        ("/t{missing != null}.a", None),
        ('/t{text != "C:\\data"}.a', 2),
        ("2d/scan.a", 2),
        # Functions
        ("$c.mul(2)", 20),
        ("[1, 2].gradient([2, 1])[0]", -1),
        ("/t.list.gradient(/t.falling)[0]", -1),
        ("/t.list.gradient([1, 1, 2])", None),
        ('/t.list.gradient("a")', None),
        ("/t.list.sub(1)", [0, 1, 2]),
        ("/t.list.contains(null)", None),
        ('/t.list.contains("a")', None),
        ("/t.list.contains(9)", False),
        ('/t.text.@contains("x")', True),
        ("/t.list.contains(-1)", False),
        ("/t.infinite.sum()", math.inf),
        ("/t.infinities.sum()", math.nan),
        ("/t.huge.sum()", math.inf),
        ('/t.a.starts_with("a")', None),
        ("/t.a.length()", None),
        ("/t.a.upper()", None),
        ("/t.list.int()", None),
        ("/t.list.float()", None),
        ("/t.list.string()", None),
        ("/t.list.bool()", None),
        ('bool("no")', None),
        ("int(1.5e300)", None),
        ('float("NaN")', math.nan),
        ("string(7.0)", "7"),
        ("string(0.0)", "0"),
        ("string(0.00001)", "0.00001"),
        ("string(1e-7)", "1e-7"),
        ("string(1.5e+21)", "1.5e+21"),
        ("string(/t.nan)", "NaN"),
        ("string(/t.inf)", "Infinity"),
        ("string(-/t.inf)", "-Infinity"),
        ("/t.a.product(a, b)", None),
        ("/t.product(a, b)", 10),
        ("/t.product(a, $c,)", 20),
        ('"\\u0041\\n"', "A\n"),
        ('"topic name".a', 2),
        ("'it\\'s'", "it's"),
    ],
)
def test_expression(source: str, expected: object) -> None:
    result = parse_message_path(source).apply(MESSAGE, {"c": 10, "i": 1, "x": "x"})

    if isinstance(expected, float):
        assert result == pytest.approx(expected, nan_ok=True)
    else:
        assert result == expected


HALF = math.sqrt(0.5)


@pytest.mark.parametrize(
    ("order", "roll", "pitch", "yaw"),
    [("rpy", 0, 90, 0), ("ypr", 0, 90, 0), ("yrp", 0, 90, 0)],
)
def test_euler_angles_quarter_turn_about_y(
    order: str, roll: float, pitch: float, yaw: float
) -> None:
    angles = parse_message_path(f"/t.{order}()").apply({"x": 0, "y": HALF, "z": 0, "w": HALF})

    assert [math.degrees(x) for x in (angles.roll, angles.pitch, angles.yaw)] == pytest.approx(
        [roll, pitch, yaw]
    )


def test_euler_angles_gimbal_lock_of_yrp() -> None:
    angles = parse_message_path("/t.yrp()").apply({"x": HALF, "y": 0, "z": 0, "w": HALF})

    assert (angles.roll, angles.pitch, angles.yaw) == pytest.approx((math.pi / 2, 0, 0))


def test_euler_angles_of_zero_quaternion() -> None:
    zero = {"x": 0, "y": 0, "z": 0, "w": 0}

    assert parse_message_path("/t.rpy()").apply(zero) is None


def test_euler_angles_orders_differ() -> None:
    """Hand-calculated: 90 degrees about Z, then 90 degrees about the new X."""
    quaternion = {"x": 0.5, "y": 0.5, "z": 0.5, "w": 0.5}

    ypr = parse_message_path("/t.ypr()").apply(quaternion)
    rpy = parse_message_path("/t.rpy()").apply(quaternion)

    assert (ypr.roll, ypr.pitch, ypr.yaw) == pytest.approx((math.pi / 2, 0, math.pi / 2))
    assert rpy.pitch == pytest.approx(math.pi / 2)


@pytest.mark.parametrize(
    "source",
    [
        "/a.x +",
        "/a.x + and",
        "/a.x.",
        "/a.x[1",
        "/a.x{y}",
        "/a.x{y==}",
        "/a.x{in []}",
        "abs()",
        "abs(/a.x",
        "(/a.x",
        '"bad \\q"',
        "/a.x==2",  # Needs spaces, as `-` and `/` do
        "1.",
        "/a.x /b",
        "and",
        "",
        "(" * 5000,
    ],
)
def test_syntax_error(source: str) -> None:
    with pytest.raises(LarkError, match="Cannot read message path at position") as error:
        parse_message_path(source)

    assert isinstance(error.value, MessagePathError)


def test_syntax_error_position() -> None:
    with pytest.raises(MessagePathError, match="position 8:"):
        parse_message_path("/a.x + !")


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ("/a.x + /b.x", "only use one topic, not /a, /b"),
        ("/a.x.delta() * /a.y", "only be combined with constants"),
        ("/a.x.delta() + /a.y.delta()", "only be combined with constants"),
        ("atan2(/a.x)", "Wrong number of arguments for 'atan2'"),
        ("array(/a.x, /a.y)", "Wrong number of arguments for 'array'"),
        ("/a.x.nothing()", "Unknown math modifier 'nothing'"),
        ("/a.product(x, /a.y)", "cannot be combined"),
        ("/a.x.delta(1)", "Unknown math modifier 'delta'"),
    ],
)
def test_parse_invalid_expression(source: str, match: str) -> None:
    with pytest.raises(MessagePathError, match=match):
        parse_message_path(source)


@pytest.mark.parametrize("source", ["/a.x + $missing", "/a.x[:].add($missing)", "/a.x.abs(1)"])
def test_usage_errors_are_raised(source: str) -> None:
    """What is wrong for every message is an error, and not only a missing value."""
    with pytest.raises(MessagePathError):
        parse_message_path(f"({source}) == 1").apply({"x": [1]})
    with pytest.raises(MessagePathError):
        parse_message_path(source).apply({"x": [1]})


def test_missing_field_of_all_elements_is_an_error() -> None:
    with pytest.raises(MessagePathError, match="Field 'z' not found"):
        parse_message_path("/a.items[:].z").apply({"items": [{"y": 1}, {"y": 2}]})


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/a.x > 1", True),
        ("not /a.x > 1", True),
        ("/a.x == 1 or /a.y == 1", True),
        ("/a.s.contains(1)", True),
        ("contains(/a.s, /a.x)", True),
        ("(/a.s.lower()).contains(1)", True),
        ("-/a.x", False),
        ("/a.x", False),
        ("/a", False),
        ("42", False),
    ],
)
def test_is_condition(source: str, expected: bool) -> None:
    assert parse_message_path(source).is_condition is expected


def test_replace_child_of_a_constant() -> None:
    constant, other = parse_message_path("1").root, parse_message_path("2").root

    assert constant is not None
    assert other is not None
    assert constant.replace_child(other, other) is constant


@pytest.mark.parametrize(
    ("path", "is_condition"),
    [("/t.a.@@max <= 5", True), ("/t.a.@@max * 5", False), ("/t.a.@@max", False)],
)
def test_is_condition_after_stream(path: str, is_condition: bool) -> None:
    assert parse_message_path(path).is_condition is is_condition


def test_is_condition_of_parts() -> None:
    root = parse_message_path("-(/a.s.contains(1)) + (/a.x + 1).bool()").root

    assert root is not None
    left, right = root.children()
    assert left.children()[0].is_condition
    assert right.is_condition


def _observe(source: str, values: list[Any], times: list[float] | None = None) -> list[Any]:
    evaluator = MessagePathEvaluator(parse_message_path(source))
    seconds = times or list(range(len(values)))
    return [
        evaluator.observe({"x": value, "y": 10}, round(time * 1e9))
        for value, time in zip(values, seconds, strict=True)
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/a.x.delta()", [NO_OUTPUT, 2, 4]),
        ("/a.x.delta().abs() * 10 + 1", [NO_OUTPUT, 21, 41]),
        ("1 - /a.x.delta()", [NO_OUTPUT, -1, -3]),
        ("-(/a.x.delta())", [NO_OUTPUT, -2, -4]),
        ("(/a.x - /a.y).delta()", [NO_OUTPUT, 2, 4]),
        ("abs(/a.x.delta() - 3).mul(2)", [NO_OUTPUT, 2, 2]),
        ("hypot(/a.x.delta(), 0)", [NO_OUTPUT, 2, 4]),
        ("[1, /a.x.delta()].max()", [NO_OUTPUT, 2, 4]),
        ('/a.x.delta() + "a"', [NO_OUTPUT, None, None]),
        ("/a.x.integral()", [NO_OUTPUT, 2, 7]),
    ],
)
def test_function_over_time(source: str, expected: list[Any]) -> None:
    assert _observe(source, [1, 3, 7]) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, math.nan, "text", 3], [NO_OUTPUT, NO_OUTPUT, NO_OUTPUT, 6]),
        # An area that is too large for a float
        ([1.5e308, 1.7e308, 1e307], [NO_OUTPUT, NO_OUTPUT, NO_OUTPUT]),
    ],
)
def test_integral_skips_invalid_samples(values: list[Any], expected: list[Any]) -> None:
    times = [0, 1, 3] if len(values) == 3 else None

    assert _observe("/a.x.integral()", values, times) == expected


def test_integral_restarts_when_time_goes_back() -> None:
    assert _observe("/a.x.integral()", [1, 1, 1, 1], [5, 6, 0, 2]) == [NO_OUTPUT, 1, NO_OUTPUT, 2]


def test_reducer_of_expression() -> None:
    evaluator = MessagePathEvaluator(parse_message_path("(/a.x * 2).@@max"))
    for time, value in enumerate([1, 5, 3]):
        assert evaluator.observe({"x": value}, time) is NO_OUTPUT

    assert evaluator.finalize() == 10
