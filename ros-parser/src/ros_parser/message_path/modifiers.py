"""Math modifier implementations for message-path ``.@op`` segments.

Each function registers itself — together with its dispatch ``kind`` and input
requirements — with the modifier registry in
:mod:`ros_parser.message_path.models` via the ``@modifier`` decorator. Importing
this module populates that registry as a side effect; ``models`` imports it so
the registry is always complete.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral, Real
from operator import neg
from typing import Any

from ros_parser.message_path.models import (
    _ARRAY_TYPES,
    _FLOAT64_TYPE,
    _MISSING,
    _NUMERIC_TYPE_NAMES,
    ComparisonOperator,
    IncomparableError,
    MessagePathError,
    _array_type,
    _compare,
    _field_not_found_message,
    _is_number,
    _lookup_field,
    _value_family,
    divide,
    modifier,
)
from ros_parser.models import Field, MessageDefinition, Type

_INT64_TYPE = Type(type_name="int64", package_name=None)

_EULER_RETURN_DEF = MessageDefinition(
    name="EulerAngles",
    fields_all=[Field(type=_FLOAT64_TYPE, name=n) for n in ("roll", "pitch", "yaw")],
)
_QUAT_RETURN_DEF = MessageDefinition(
    name="Quaternion",
    fields_all=[Field(type=_FLOAT64_TYPE, name=n) for n in ("x", "y", "z", "w")],
)


@dataclass
class EulerAngles:
    """Roll, pitch, yaw Euler angles (radians). Supports attribute access like Foxglove."""

    roll: float
    pitch: float
    yaw: float


@dataclass
class Quaternion:
    """Quaternion (x, y, z, w). Supports attribute access like Foxglove."""

    x: float
    y: float
    z: float
    w: float


def _get_field(obj: Any, name: str) -> Any:
    """Get a field from an object, supporting both dict and attribute access."""
    value = _lookup_field(obj, name)
    if value is not _MISSING:
        return value
    raise MessagePathError(_field_not_found_message(obj, name))


@modifier("add", min_args=1)
def _add(value: float, *args: float) -> float:
    """Add multiple values."""
    return value + sum(args)


@modifier("sub", min_args=1)
def _sub(value: float, *args: float) -> float:
    """Subtract multiple values from the initial value."""
    return value - sum(args)


@modifier("mul", min_args=1)
def _mul(value: float, *args: float) -> float:
    """Multiply by multiple values."""
    result = value
    for arg in args:
        result *= arg
    return result


@modifier("div", min_args=1, max_args=1)
def _div(value: float, divisor: float) -> float:
    """Divide; by zero it is infinite, or NaN for 0 / 0."""
    return divide(value, divisor)


_MAX_DIGITS = 308  # More have no effect on a float, or round it to zero


@modifier("round", min_args=0, max_args=1)
def _round(value: float, precision: float = 0) -> int | float:
    """Round halves up like JavaScript, and not to even numbers like Python."""
    if not math.isfinite(value):
        return value
    digits = int(precision)
    if abs(digits) > _MAX_DIGITS:
        return value if digits > 0 else 0.0
    factor = 10**digits
    scaled = value * factor
    if not math.isfinite(scaled):
        return value
    below = math.floor(scaled)
    rounded = below + 1 if scaled - below >= 0.5 else below
    return rounded if precision == 0 else rounded / factor


def _numeric_array(obj: Any, operation: str) -> list[int | float]:
    if isinstance(obj, (str, Mapping)) or not isinstance(obj, Iterable):
        raise MessagePathError(f"{operation} requires a numeric array")
    values: list[int | float] = []
    for value in obj:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise MessagePathError(f"{operation} requires a numeric array")
        values.append(int(value) if isinstance(value, Integral) else float(value))
    return values


def _has_nan(values: Iterable[float]) -> bool:
    return any(isinstance(value, float) and math.isnan(value) for value in values)


def _array_min(obj: Any) -> int | float | None:
    """Return the minimum array element, or None for an empty array."""
    values = _numeric_array(obj, "min")
    return _min(*values) if values else None


def _array_max(obj: Any) -> int | float | None:
    """Return the maximum array element, or None for an empty array."""
    values = _numeric_array(obj, "max")
    return _max(*values) if values else None


def _sum(values: list[int | float]) -> int | float:
    """Exact for integers, and infinite or NaN where floats are."""
    if all(isinstance(value, int) for value in values):
        return sum(values)
    try:
        return math.fsum(values)
    except (ValueError, OverflowError):
        return sum(values)


def _argument_min(values: list[int | float]) -> float:
    return float(min(values))


def _argument_max(values: list[int | float]) -> float:
    return float(max(values))


def _argument_sum(values: list[int | float]) -> float:
    return math.fsum(values)


def _argument_mean(values: list[int | float]) -> float:
    return math.fsum(values) / len(values)


def _argument_rms(values: list[int | float]) -> float:
    return math.sqrt(math.fsum(value * value for value in values) / len(values))


def _argument_product(values: list[int | float]) -> float:
    return float(math.prod(values))


@modifier(
    "min",
    array_reducer=_array_min,
    argument_reducer=_argument_min,
    preserves_element_type=True,
    min_args=0,
    max_args=None,
)
def _min(*args: float) -> float:
    """Return minimum of a scalar and its arguments, or reduce a bare array."""
    return math.nan if _has_nan(args) else min(args)


@modifier(
    "max",
    array_reducer=_array_max,
    argument_reducer=_argument_max,
    preserves_element_type=True,
    min_args=0,
    max_args=None,
)
def _max(*args: float) -> float:
    """Return maximum of a scalar and its arguments, or reduce a bare array."""
    return math.nan if _has_nan(args) else max(args)


@modifier(
    "sum",
    kind="aggregate",
    argument_reducer=_argument_sum,
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=None,
)
def _aggregate_sum(obj: Any) -> int | float:
    """Return the sum of an array."""
    return _sum(_numeric_array(obj, "sum"))


@modifier(
    "mean",
    kind="aggregate",
    argument_reducer=_argument_mean,
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=None,
)
def _aggregate_mean(obj: Any) -> float | None:
    """Return the arithmetic mean, or None for an empty array."""
    values = _numeric_array(obj, "mean")
    return _sum(values) / len(values) if values else None


@modifier(
    "rms",
    kind="aggregate",
    argument_reducer=_argument_rms,
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=None,
)
def _aggregate_rms(obj: Any) -> float | None:
    """Return the root mean square, or None for an empty array."""
    values = _numeric_array(obj, "rms")
    return math.sqrt(_sum([value * value for value in values]) / len(values)) if values else None


@modifier(
    "product",
    kind="object",
    argument_reducer=_argument_product,
    return_type=_FLOAT64_TYPE,
    min_args=1,
    max_args=None,
)
def _product(_obj: Any, *values: float) -> float:
    """Multiply numeric field references, variables, and literal arguments."""
    return float(math.prod(values))


@modifier("wrap_angle", min_args=0, max_args=0)
def _wrap_angle(value: float) -> float:
    """Wrap angle to [-pi, pi] range."""
    return (value + math.pi) % (2 * math.pi) - math.pi


@modifier("sign", min_args=0, max_args=0)
def _sign(value: float) -> int | float:
    """Return the sign of a numeric value: 1, -1, or 0."""
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0 if value == 0 else value


@modifier("clamp", min_args=2, max_args=2)
def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value to the inclusive [lo, hi] range."""
    if lo > hi:
        raise MessagePathError(f"clamp requires lo <= hi, got lo={lo}, hi={hi}")
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _create_rounding(function: Callable[[float], int]) -> Callable[[float], int | float]:
    return lambda value: function(value) if math.isfinite(value) else value


def _create_logarithm(function: Callable[[float], float], pole: int) -> Callable[[float], float]:
    return lambda value: -math.inf if value == pole else function(value)


# Stdlib numeric functions have no extra metadata; register them in bulk.
for _name, _builtin in {
    "abs": abs,
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "ceil": _create_rounding(math.ceil),
    "cos": math.cos,
    "floor": _create_rounding(math.floor),
    "log": _create_logarithm(math.log, 0),
    "log1p": _create_logarithm(math.log1p, -1),
    "log2": _create_logarithm(math.log2, 0),
    "log10": _create_logarithm(math.log10, 0),
    "negative": neg,
    "sin": math.sin,
    "sqrt": math.sqrt,
    "tan": math.tan,
    "trunc": _create_rounding(math.trunc),
    "degrees": math.degrees,
    "radians": math.radians,
}.items():
    modifier(_name, min_args=0, max_args=0)(_builtin)


@modifier(
    "length",
    kind="object",
    requires_array=True,
    accepts_text=True,
    return_type=_INT64_TYPE,
    min_args=0,
    max_args=0,
)
def _length(obj: Any) -> int:
    """Return the number of elements in an array, or of characters in a text."""
    if not isinstance(obj, (*_ARRAY_TYPES, str)):
        raise MessagePathError("length requires an array or a text")
    return len(obj)


@modifier(
    "norm",
    kind="object",
    requires_fields=("x", "y"),
    accepts_array=True,
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=0,
    numeric_fields=("x", "y", "z"),
)
def _norm(obj: Any) -> float:
    """Euclidean norm of a numeric array or object with x/y and optional z fields."""
    try:
        values = _numeric_array(obj, "norm")
        return math.sqrt(sum(value * value for value in values))
    except MessagePathError:
        pass

    try:
        x = _get_field(obj, "x")
        y = _get_field(obj, "y")
    except MessagePathError:
        raise MessagePathError(
            "norm requires a numeric array or object with x, y and optional z fields"
        ) from None
    z = _lookup_field(obj, "z")
    if z is _MISSING:
        z = 0
    return math.sqrt(x * x + y * y + z * z)


def _quaternion_to_matrix(obj: Any, operation: str) -> list[list[float]]:
    try:
        x, y, z, w = (_get_field(obj, name) for name in ("x", "y", "z", "w"))
    except MessagePathError:
        raise MessagePathError(f"{operation} requires an object with x, y, z, w fields") from None
    length = math.hypot(x, y, z, w)
    if length == 0:
        raise MessagePathError(f"{operation} requires a quaternion that is not zero")
    x, y, z, w = x / length, y / length, z / length, w / length
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _middle_angle(sine: float) -> tuple[float, bool]:
    """Angle about the second axis, and whether the other two are one (gimbal lock)."""
    return math.asin(max(-1.0, min(1.0, sine))), abs(sine) >= 0.9999999


_euler_modifier = functools.partial(
    modifier,
    kind="object",
    requires_fields=("x", "y", "z", "w"),
    return_def=_EULER_RETURN_DEF,
    min_args=0,
    max_args=0,
    numeric_fields=("x", "y", "z", "w"),
)


@_euler_modifier("rpy")
def _quaternion_to_rpy(obj: Any) -> EulerAngles:
    """Convert a quaternion to Euler angles about X, then Y, then Z."""
    m = _quaternion_to_matrix(obj, "rpy")
    pitch, is_locked = _middle_angle(m[0][2])
    if is_locked:
        return EulerAngles(roll=math.atan2(m[2][1], m[1][1]), pitch=pitch, yaw=0.0)
    return EulerAngles(
        roll=math.atan2(-m[1][2], m[2][2]), pitch=pitch, yaw=math.atan2(-m[0][1], m[0][0])
    )


@_euler_modifier("ypr")
def _quaternion_to_ypr(obj: Any) -> EulerAngles:
    """Convert a quaternion to Euler angles about Z, then Y, then X."""
    m = _quaternion_to_matrix(obj, "ypr")
    pitch, is_locked = _middle_angle(-m[2][0])
    if is_locked:
        return EulerAngles(roll=0.0, pitch=pitch, yaw=math.atan2(-m[0][1], m[1][1]))
    return EulerAngles(
        roll=math.atan2(m[2][1], m[2][2]), pitch=pitch, yaw=math.atan2(m[1][0], m[0][0])
    )


@_euler_modifier("yrp")
def _quaternion_to_yrp(obj: Any) -> EulerAngles:
    """Convert a quaternion to Euler angles about Z, then X, then Y."""
    m = _quaternion_to_matrix(obj, "yrp")
    roll, is_locked = _middle_angle(m[2][1])
    if is_locked:
        return EulerAngles(roll=roll, pitch=0.0, yaw=math.atan2(m[1][0], m[0][0]))
    return EulerAngles(
        roll=roll, pitch=math.atan2(-m[2][0], m[2][2]), yaw=math.atan2(-m[0][1], m[1][1])
    )


@modifier(
    "quat",
    kind="object",
    requires_fields=("roll", "pitch", "yaw"),
    return_def=_QUAT_RETURN_DEF,
    min_args=0,
    max_args=0,
    numeric_fields=("roll", "pitch", "yaw"),
)
def _euler_to_quaternion(obj: Any) -> Quaternion:
    """Convert roll/pitch/yaw fields to Quaternion(x, y, z, w)."""
    try:
        roll = _get_field(obj, "roll")
        pitch = _get_field(obj, "pitch")
        yaw = _get_field(obj, "yaw")
    except MessagePathError:
        raise MessagePathError("quat requires an object with roll, pitch, yaw fields") from None

    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy

    return Quaternion(x=qx, y=qy, z=qz, w=qw)


@modifier(
    "magnitude",
    kind="object",
    requires_array=True,
    requires_numeric_array=True,
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=0,
)
def _magnitude(obj: Any) -> float:
    """L2 norm of a list/array/sequence of numbers."""
    values = _numeric_array(obj, "magnitude")
    return math.sqrt(sum(value * value for value in values))


@modifier(
    "to_sec",
    kind="object",
    requires_fields=("sec", "nanosec"),
    return_type=_FLOAT64_TYPE,
    min_args=0,
    max_args=0,
    numeric_fields=("sec", "nanosec"),
)
def _to_sec(obj: Any) -> float:
    """Convert a Time/Duration {sec, nanosec} to float seconds."""
    try:
        sec = _get_field(obj, "sec")
        nanosec = _get_field(obj, "nanosec")
    except MessagePathError:
        raise MessagePathError("to_sec requires an object with sec, nanosec fields") from None
    return sec + nanosec * 1e-9


@modifier(
    "to_nsec",
    kind="object",
    requires_fields=("sec", "nanosec"),
    return_type=_INT64_TYPE,
    min_args=0,
    max_args=0,
    numeric_fields=("sec", "nanosec"),
)
def _to_nsec(obj: Any) -> int:
    """Convert a Time/Duration {sec, nanosec} to int nanoseconds."""
    try:
        sec = _get_field(obj, "sec")
        nanosec = _get_field(obj, "nanosec")
    except MessagePathError:
        raise MessagePathError("to_nsec requires an object with sec, nanosec fields") from None
    return sec * 1_000_000_000 + nanosec


# --- Functions of FoxQL that give no result for a value that they do not support ---

_STRING_TYPE = Type(type_name="string", package_name=None)
_BOOL_TYPE = Type(type_name="bool", package_name=None)

_MIN_INTEGER = -(2**63)
_MAX_INTEGER = 2**64 - 1

_INTEGER_RE = re.compile(
    r"([+-]?)(?:([0-9]{1,100})|(0x[0-9a-f]{1,100}|0o[0-7]{1,100}|0b[01]{1,100}))", re.IGNORECASE
)
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?", re.IGNORECASE)
_SPECIAL_RE = re.compile(r"[+-]?inf(?:inity)?|nan", re.IGNORECASE)


def _create_type_rule(result: Type, *families: str) -> Callable[[Type], Type | None]:
    """The result type for single values, or nothing if they are of another kind."""
    return lambda type_: result if _value_family(type_) in families else None


def _numbers_rule(result: Type | None) -> Callable[[Type], Type | None]:
    """The result type for an array of numbers; the same array without one."""

    def resolve(type_: Type) -> Type | None:
        if not type_.is_array or type_.type_name not in _NUMERIC_TYPE_NAMES:
            return None
        if result is not None:
            return result
        is_float = type_.type_name.startswith("float")
        return _array_type(_FLOAT64_TYPE if is_float else _INT64_TYPE)

    return resolve


def _numbers(obj: Any) -> list[int | float] | None:
    if not isinstance(obj, _ARRAY_TYPES):
        return None
    values = list(obj)
    return values if all(map(_is_number, values)) else None


def _text_modifier(
    name: str, result: Type, *, args: int = 0
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return modifier(
        name,
        kind="value",
        resolve_type=_create_type_rule(result, "text"),
        min_args=args,
        max_args=args,
    )


def _cast(name: str, result: Type) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return modifier(
        name,
        kind="value",
        resolve_type=_create_type_rule(result, "number", "text", "boolean"),
        min_args=0,
        max_args=0,
    )


def _array_modifier(
    name: str, result: Type | None, *, max_args: int = 0
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return modifier(
        name, kind="value", resolve_type=_numbers_rule(result), min_args=0, max_args=max_args
    )


@_cast("int", _INT64_TYPE)
def _int(value: Any) -> int | None:
    """Convert to an integer of 64 bits: a whole text, or a number without its decimals."""
    result = None
    if isinstance(value, str):
        match = _INTEGER_RE.fullmatch(value.strip())
        if match is not None:
            digits = int(match[2]) if match[2] is not None else int(match[3], 0)
            result = -digits if match[1] == "-" else digits
    elif isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        result = int(value)
    return result if result is not None and _MIN_INTEGER <= result <= _MAX_INTEGER else None


@_cast("float", _FLOAT64_TYPE)
def _float(value: Any) -> float | None:
    """Convert to a float; a text with a unit or a number that is too large has no result."""
    if not isinstance(value, str):
        try:
            return float(value) if isinstance(value, (int, float)) else None
        except OverflowError:
            return None
    text = value.strip()
    if _SPECIAL_RE.fullmatch(text):
        return float(text)
    if _DECIMAL_RE.fullmatch(text) is None:
        return None
    number = float(text)
    return number if math.isfinite(number) else None


@_cast("string", _STRING_TYPE)
def _string(value: Any) -> str | None:
    """Convert to text, in the format of JavaScript."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _float_to_text(value)
    return str(value) if isinstance(value, (int, str)) else None


def _float_to_text(value: float) -> str:
    if not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "0"
    if 1e-6 <= abs(value) < 1e21:
        return format(Decimal(repr(value)), "f").removesuffix(".0")
    return re.sub(r"(?:\.0)?e([+-])0?", r"e\1", repr(value))


@_cast("bool", _BOOL_TYPE)
def _bool(value: Any) -> bool | None:
    """Convert a flag: a boolean, 0, 1, or one of these as text."""
    if isinstance(value, str):
        return {"true": True, "1": True, "false": False, "0": False}.get(value.strip().lower())
    return bool(value) if isinstance(value, (int, float)) and value in (0, 1) else None


@_text_modifier("lower", _STRING_TYPE)
def _lower(value: Any) -> str | None:
    """Convert a text to lowercase."""
    return value.lower() if isinstance(value, str) else None


@_text_modifier("upper", _STRING_TYPE)
def _upper(value: Any) -> str | None:
    """Convert a text to uppercase."""
    return value.upper() if isinstance(value, str) else None


@_text_modifier("starts_with", _BOOL_TYPE, args=1)
def _starts_with(value: Any, prefix: Any) -> bool | None:
    """Return whether a text begins with another one."""
    is_text = isinstance(value, str) and isinstance(prefix, str)
    return value.startswith(prefix) if is_text else None


@_text_modifier("ends_with", _BOOL_TYPE, args=1)
def _ends_with(value: Any, suffix: Any) -> bool | None:
    """Return whether a text ends with another one."""
    is_text = isinstance(value, str) and isinstance(suffix, str)
    return value.endswith(suffix) if is_text else None


def _resolve_contains(type_: Type) -> Type | None:
    return _BOOL_TYPE if type_.is_array or _value_family(type_) == "text" else None


@modifier("contains", kind="value", resolve_type=_resolve_contains, min_args=1, max_args=1)
def _contains(value: Any, searched: Any) -> bool | None:
    """Return whether a text has another one in it, or an array an element."""
    if isinstance(value, str):
        return searched in value if isinstance(searched, str) else None
    if not isinstance(value, _ARRAY_TYPES) or searched is None:
        return None
    has_comparable = len(value) == 0
    for item in value:
        try:
            if _compare(item, ComparisonOperator.EQUAL, searched):
                return True
        except IncomparableError:
            continue
        has_comparable = True
    return False if has_comparable else None


@_array_modifier("diff", None)
def _diff(value: Any) -> list[int | float] | None:
    """Return each next element minus the current one."""
    values = _numbers(value)
    return None if values is None else [b - a for a, b in itertools.pairwise(values)]


@_array_modifier("cumsum", None)
def _cumsum(value: Any) -> list[int | float] | None:
    """Return the running sum."""
    values = _numbers(value)
    return None if values is None else list(itertools.accumulate(values))


@_array_modifier("gradient", _array_type(_FLOAT64_TYPE), max_args=1)
def _gradient(value: Any, spacing: Any = 1) -> list[float] | None:
    """Return the slope at each element: centered inside, one-sided at the ends."""
    values = _numbers(value)
    if values is None or len(values) < 2:
        return None
    if _is_number(spacing):
        if not 0 < spacing < math.inf:
            return None
        places: list[int | float] | None = None
    else:
        places = _numbers(spacing)
        if places is None or len(places) != len(values) or not all(map(math.isfinite, places)):
            return None
        pairs = list(itertools.pairwise(places))
        if not (all(a < b for a, b in pairs) or all(a > b for a, b in pairs)):
            return None
    last = len(values) - 1
    slopes: list[float] = []
    for index in range(len(values)):
        start, end = max(0, index - 1), min(last, index + 1)
        run = (end - start) * spacing if places is None else places[end] - places[start]
        slopes.append(divide(values[end] - values[start], run))
    return slopes


def _index_of_extremum(value: Any, find: Callable[[list[int | float]], int | float]) -> int | None:
    values = _numbers(value)
    return values.index(find(values)) if values and not _has_nan(values) else None


@_array_modifier("argmin", _INT64_TYPE)
def _argmin(value: Any) -> int | None:
    """Return the index of the first smallest element."""
    return _index_of_extremum(value, min)


@_array_modifier("argmax", _INT64_TYPE)
def _argmax(value: Any) -> int | None:
    """Return the index of the first largest element."""
    return _index_of_extremum(value, max)


def _array_to_quaternion(value: Any) -> tuple[int | float, ...] | None:
    values = _numbers(value)
    is_valid = values is not None and len(values) == 4 and all(map(math.isfinite, values))
    return tuple(values) if is_valid and values is not None else None


_quaternion_array_modifier = functools.partial(
    modifier,
    kind="value",
    resolve_type=_numbers_rule(Type(type_name="Quaternion", package_name=None)),
    return_def=_QUAT_RETURN_DEF,
    min_args=0,
    max_args=0,
)


@_quaternion_array_modifier("quat_xyzw")
def _quat_xyzw(value: Any) -> Quaternion | None:
    """Read an array of x, y, z, w as a quaternion."""
    numbers = _array_to_quaternion(value)
    return None if numbers is None else Quaternion(*numbers)


@_quaternion_array_modifier("quat_wxyz")
def _quat_wxyz(value: Any) -> Quaternion | None:
    """Read an array of w, x, y, z as a quaternion."""
    numbers = _array_to_quaternion(value)
    return None if numbers is None else Quaternion(*numbers[1:], w=numbers[0])
