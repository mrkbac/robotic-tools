"""Expressions over the fields of one message, like ``/motor.commanded - /motor.measured``."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ros_parser.models import Type

from .models import (
    _ARRAY_TYPES,
    _FLOAT64_TYPE,
    _MISSING,
    Action,
    ComparisonOperator,
    Expression,
    FieldResolutionError,
    FilterExpression,
    IncomparableError,
    MathModifier,
    MessagePathError,
    MessagePathUsageError,
    PathSegment,
    ResolvedType,
    Selection,
    StreamModifier,
    ValidationError,
    Variable,
    _array_type,
    _compare,
    _element_type,
    _is_number,
    _resolve_variable,
    _to_float,
    _value_family,
    apply_segments,
    divide,
    resolve_segments,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ros_parser.models import MessageDefinition

    from .models import MessagePathVariables

    Definitions = dict[str, MessageDefinition]

_BOOL_TYPE = Type(type_name="bool")
_INT64_TYPE = Type(type_name="int64")
_STRING_TYPE = Type(type_name="string")

_COMPARISONS = {operator.value: operator for operator in ComparisonOperator}
_LOGIC = {"and", "or"}

# Integers beyond 64 bits become floats, which bounds the work and the size of a result
_EXACT_LIMIT = 1 << 64
_MAX_EXACT_EXPONENT = 64


def _power(base: float, exponent: float) -> float:
    try:
        return math.pow(base, exponent)
    except OverflowError:
        return -math.inf if base < 0 and exponent % 2 == 1 else math.inf
    except ValueError:
        return math.inf if base == 0 else math.nan


def _calculate(operator: str, left: Any, right: Any) -> Any:
    """Exact for integers of up to 64 bits, except for a division."""
    if not (_is_number(left) and _is_number(right)):
        return _MISSING
    is_exact = (
        isinstance(left, int)
        and isinstance(right, int)
        and max(abs(left), abs(right)) < _EXACT_LIMIT
        and operator != "/"
        and not (operator == "**" and not 0 <= right <= _MAX_EXACT_EXPONENT)
    )
    if not is_exact:
        left, right = _to_float(left), _to_float(right)
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    if operator == "/":
        return divide(left, right)
    if operator == "**":
        return left**right if is_exact else _power(left, right)
    if right == 0:
        return _MISSING if is_exact else math.nan
    return left % right  # With the sign of the divisor, as in FoxQL


def _is_nan(value: float) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _is_infinite_or_nan(value: Any) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def _truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return value != 0 and not _is_nan(value) if _is_number(value) else None


def _combine(operator: str, left: Any, right: Any) -> Any:
    """``and`` or ``or``: one side can decide without the other."""
    sides = [_truth(left), _truth(right)]
    is_deciding = operator == "or"
    if is_deciding in sides:
        return is_deciding
    return _MISSING if None in sides else not is_deciding


def _compare_finite(operator: str, left: Any, right: Any) -> Any:
    if left is None or right is None:
        return _MISSING
    is_ordered = operator not in {"==", "!="}
    if is_ordered and (_is_infinite_or_nan(left) or _is_infinite_or_nan(right)):
        return _MISSING
    try:
        return _compare(left, _COMPARISONS[operator], right)
    except IncomparableError:
        return _MISSING


def _map_elements(function: Callable[..., Any], values: Sequence[Any]) -> Any:
    """Call a function with single values, or for each position of lists of the same length."""
    lists = [value for value in values if isinstance(value, _ARRAY_TYPES)]
    if not lists:
        return function(*values)
    length = len(lists[0])
    if any(len(each) != length for each in lists):
        return _MISSING
    columns = [value if isinstance(value, _ARRAY_TYPES) else [value] * length for value in values]
    results = [function(*row) for row in zip(*columns, strict=True)]
    if any(isinstance(each, Selection) for each in lists):
        return Selection(results)
    return [None if result is _MISSING else result for result in results]


def _is_null(expression: Expression) -> bool:
    return isinstance(expression, Literal) and expression.value is None


def _replace(
    expressions: Sequence[Expression], child: Expression, replacement: Expression
) -> list[Expression]:
    return [replacement if each is child else each for each in expressions]


def _resolve_operand(type_: Type | None, family: str, operator: str) -> None:
    if type_ is not None and _value_family(_element_type(type_)) != family:
        raise ValidationError(f"'{operator}' needs a {family}, got '{type_}'")


@dataclass
class Literal(Expression):
    """A constant number, text, boolean or null."""

    value: bool | int | float | str | None

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:  # noqa: ARG002
        return self.value

    def resolve(
        self,
        message: ResolvedType,  # noqa: ARG002
        all_definitions: Definitions,  # noqa: ARG002
    ) -> ResolvedType:
        types: dict[type, Type] = {
            bool: _BOOL_TYPE,
            int: _INT64_TYPE,
            float: _FLOAT64_TYPE,
            str: _STRING_TYPE,
        }
        return ResolvedType(None if self.value is None else types[type(self.value)])


@dataclass
class VariableRef(Expression):
    """A variable like ``$scale``."""

    name: str

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:  # noqa: ARG002
        return _resolve_variable(Variable(self.name), variables)

    def resolve(
        self,
        message: ResolvedType,  # noqa: ARG002
        all_definitions: Definitions,  # noqa: ARG002
    ) -> ResolvedType:
        return ResolvedType(None)


@dataclass
class CurrentValue(Expression):
    """What a function over several messages gives, in the math after it."""

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:  # noqa: ARG002
        return message

    def resolve(
        self,
        message: ResolvedType,
        all_definitions: Definitions,  # noqa: ARG002
    ) -> ResolvedType:
        return message


@dataclass
class PathRef(Expression):
    """A path into the message, like ``/a.x``."""

    topic: str
    segments: list[PathSegment]

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        return _apply_steps(message, self.segments, variables)

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        return resolve_segments(message, self.segments, all_definitions)

    def paths(self) -> Iterator[Any]:
        yield self

    def has_stream(self) -> bool:
        return any(isinstance(segment, StreamModifier) for segment in self.segments)

    @property
    def is_condition(self) -> bool:
        return _ends_in_condition(self.segments)


@dataclass
class Steps(Expression):
    """An expression with functions, fields or slices after it, like ``(/a.x + 1).abs()``."""

    expression: Expression
    segments: list[PathSegment]

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        return _apply_steps(self.expression.evaluate(message, variables), self.segments, variables)

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        source = self.expression.resolve(message, all_definitions)
        return resolve_segments(source, self.segments, all_definitions)

    def children(self) -> Sequence[Expression]:
        return (self.expression,)

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:  # noqa: ARG002
        return Steps(replacement, self.segments)

    def has_stream(self) -> bool:
        return self.expression.has_stream() or any(
            isinstance(segment, StreamModifier) for segment in self.segments
        )

    @property
    def is_condition(self) -> bool:
        return _ends_in_condition(self.segments)


def _ends_in_condition(segments: Sequence[PathSegment]) -> bool:
    return bool(segments) and segments[-1].is_condition


def _apply_steps(value: Any, segments: Sequence[Action], variables: MessagePathVariables) -> Any:
    """Like a path alone, but what fails has no value, and a selection keeps its gaps."""
    try:
        result, is_selection = apply_segments(
            value,
            segments,
            variables,
            is_selection=isinstance(value, Selection),
            is_lenient=True,
        )
    except MessagePathUsageError:
        raise
    except MessagePathError:
        return _MISSING
    return Selection(result) if is_selection else result


@dataclass
class Unary(Expression):
    """``-x``, ``+x`` or ``not x``."""

    op: str
    operand: Expression

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        return _map_elements(self._calculate, [self.operand.evaluate(message, variables)])

    def _calculate(self, value: Any) -> Any:
        if self.op == "not":
            truth = _truth(value)
            return _MISSING if truth is None else not truth
        if not _is_number(value):
            return _MISSING
        return -value if self.op == "-" else value

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        result = self.operand.resolve(message, all_definitions)
        if self.op == "not":
            is_array = result.type is not None and result.type.is_array
            return replace(result, type=_array_type(_BOOL_TYPE) if is_array else _BOOL_TYPE)
        _resolve_operand(result.type, "number", self.op)
        return result

    def children(self) -> Sequence[Expression]:
        return (self.operand,)

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:  # noqa: ARG002
        return Unary(self.op, replacement)

    @property
    def is_condition(self) -> bool:
        return self.op == "not"


@dataclass
class TruthTest(Expression):
    """An operand of ``and``, ``or`` and ``not`` in a filter, where a text is true unless empty."""

    operand: Expression

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        return _map_elements(
            lambda value: bool(value) if isinstance(value, str) else value,
            [self.operand.evaluate(message, variables)],
        )

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        return self.operand.resolve(message, all_definitions)

    def children(self) -> Sequence[Expression]:
        return (self.operand,)

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:  # noqa: ARG002
        return TruthTest(replacement)


@dataclass
class Binary(Expression):
    """Two expressions with an operator in between."""

    op: str
    left: Expression
    right: Expression

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        left = self.left.evaluate(message, variables)
        right = self.right.evaluate(message, variables)
        if self._is_null_check:
            value = right if _is_null(self.left) else left
            if isinstance(value, Selection):
                return Selection([self._check_null(each) for each in value])
            return self._check_null(value)
        if self.op in _LOGIC:
            calculate = _combine
        else:
            calculate = _compare_finite if self.op in _COMPARISONS else _calculate
        return _map_elements(lambda a, b: calculate(self.op, a, b), [left, right])

    @property
    def _is_null_check(self) -> bool:
        return self.op in {"==", "!="} and (_is_null(self.left) or _is_null(self.right))

    def _check_null(self, value: Any) -> bool:
        return (value is None or value is _MISSING) == (self.op == "==")

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        if self._is_null_check:
            try:
                value = self._null_operand.resolve(message, all_definitions)
            except ValidationError:  # A missing field equals null
                return ResolvedType(_BOOL_TYPE)
            return ResolvedType(_BOOL_TYPE, is_selection=value.is_selection)
        sides = [side.resolve(message, all_definitions) for side in self.children()]
        types = [side.type for side in sides if side.type is not None]
        result = _BOOL_TYPE
        if self.op in _COMPARISONS:
            families = {_value_family(_element_type(each)) for each in types}
            if None in families or len(families) > 1:
                names = " with ".join(f"'{each}'" for each in types)
                raise ValidationError(f"Cannot compare {names}")
        elif self.op not in _LOGIC:
            for each in types:
                _resolve_operand(each, "number", self.op)
            is_exact = len(types) == len(sides) and not any(
                each.type_name.startswith("float") for each in types
            )
            result = _INT64_TYPE if is_exact and self.op not in {"/", "**"} else _FLOAT64_TYPE
        is_selection = any(side.is_selection for side in sides)
        if not is_selection and any(each.is_array for each in types):
            result = _array_type(result)
        return ResolvedType(result, is_selection=is_selection)

    @property
    def _null_operand(self) -> Expression:
        return self.right if _is_null(self.left) else self.left

    def children(self) -> Sequence[Expression]:
        return (self.left, self.right)

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:
        return Binary(self.op, *_replace(self.children(), child, replacement))

    @property
    def is_condition(self) -> bool:
        return self.op in _COMPARISONS or self.op in _LOGIC


@dataclass
class ArrayLiteral(Expression):
    """A list like ``[1, 2, 3]``."""

    items: list[Expression]

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        values = [item.evaluate(message, variables) for item in self.items]
        return _MISSING if any(value is _MISSING for value in values) else values

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        types = {item.resolve(message, all_definitions).type for item in self.items}
        if not types:
            return ResolvedType(_array_type(_FLOAT64_TYPE))
        if types == {_INT64_TYPE, _FLOAT64_TYPE}:
            types = {_FLOAT64_TYPE}
        item_type = types.pop()
        # A list of several types or of lists has no type in a schema
        is_known = not types and item_type is not None and not item_type.is_array
        return ResolvedType(_array_type(item_type) if is_known and item_type else None)

    def children(self) -> Sequence[Expression]:
        return self.items

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:
        return ArrayLiteral(_replace(self.items, child, replacement))


def _atan2(*values: Any) -> Any:
    return math.atan2(*map(_to_float, values)) if all(map(_is_number, values)) else _MISSING


def _hypot(*values: Any) -> Any:
    return math.hypot(*map(_to_float, values)) if all(map(_is_number, values)) else _MISSING


def _concat(*values: Any) -> Any:
    return "".join(values) if all(isinstance(value, str) for value in values) else _MISSING


@dataclass(frozen=True)
class _Function:
    """A function of several values, without a first one that the others change."""

    function: Callable[..., Any]
    min_args: int
    max_args: int | None
    family: str
    result: Type


_FUNCTIONS = {
    "atan2": _Function(_atan2, 2, 2, "number", _FLOAT64_TYPE),
    "hypot": _Function(_hypot, 2, 3, "number", _FLOAT64_TYPE),
    "concat": _Function(_concat, 2, None, "text", _STRING_TYPE),
}


@dataclass
class Call(Expression):
    """A function of several expressions, like ``atan2(/a.y, /a.x)``."""

    name: str
    args: list[Expression]

    def __post_init__(self) -> None:
        function = _FUNCTIONS.get(self.name)
        minimum, maximum = (
            (function.min_args, function.max_args)
            if function is not None
            else (1, 1 if self.name == "array" else None)
        )
        if len(self.args) < minimum or (maximum is not None and len(self.args) > maximum):
            raise MessagePathUsageError(f"Wrong number of arguments for '{self.name}'")

    def evaluate(self, message: Any, variables: MessagePathVariables) -> Any:
        values = [arg.evaluate(message, variables) for arg in self.args]
        if self.name == "array":
            return self._collect(values[0])
        selections = [value for value in values if isinstance(value, Selection)]
        if not selections:
            return self._call(values)
        length = len(selections[0])
        if any(len(each) != length for each in selections):
            return _MISSING
        columns = [value if isinstance(value, Selection) else [value] * length for value in values]
        return Selection([self._call(list(row)) for row in zip(*columns, strict=True)])

    @staticmethod
    def _collect(value: Any) -> Any:
        """``array()``: one list of the selected values, or of a single one."""
        if value is None or value is _MISSING:
            return _MISSING
        if isinstance(value, Selection):
            present = [each for each in value if each is not _MISSING]
            return present if present or not value else _MISSING
        return value if isinstance(value, _ARRAY_TYPES) else [value]

    def _call(self, values: list[Any]) -> Any:
        if any(value is None or value is _MISSING for value in values):
            return _MISSING
        function = _FUNCTIONS.get(self.name)
        if function is not None:
            return function.function(*values)
        modifier = MathModifier(self.name, [], is_call=True)
        result = modifier.apply_values(values[0], values[1:])
        return _MISSING if result is None else result

    def resolve(self, message: ResolvedType, all_definitions: Definitions) -> ResolvedType:
        args = [arg.resolve(message, all_definitions) for arg in self.args]
        first = args[0]
        is_selection = any(arg.is_selection for arg in args)
        if self.name == "array":
            return ResolvedType(None if first.type is None else _array_type(first.type))
        function = _FUNCTIONS.get(self.name)
        if function is None:
            # The values of the arguments do not matter for the type
            modifier = MathModifier(self.name, [0] * (len(args) - 1), is_call=True)
            result = resolve_segments(first, [modifier], all_definitions)
            if first.is_selection and not result.is_selection:
                raise ValidationError(
                    f"'{self.name}' of a whole slice needs 'array(...)' if an argument has a topic"
                )
            return replace(result, is_selection=is_selection)
        for arg in args:
            _resolve_operand(arg.type, function.family, self.name)
        return ResolvedType(function.result, is_selection=is_selection)

    def children(self) -> Sequence[Expression]:
        return self.args

    def replace_child(self, child: Expression, replacement: Expression) -> Expression:
        return Call(self.name, _replace(self.args, child, replacement))

    @property
    def is_condition(self) -> bool:
        return MathModifier(self.name, []).is_condition


@dataclass
class ExpressionStep(Action):
    """Math with the result of a function over several messages."""

    expression: Expression

    @property
    def is_condition(self) -> bool:
        return self.expression.is_condition

    def apply(self, obj: Any, variables: MessagePathVariables) -> Any:
        result = self.expression.evaluate(obj, variables)
        return None if result is _MISSING else result

    def validate(
        self,
        current_type: Type,
        current_msgdef: MessageDefinition | None,
        all_definitions: Definitions,
    ) -> tuple[Type, MessageDefinition | None]:
        source = ResolvedType(current_type, current_msgdef)
        result = self.expression.resolve(source, all_definitions)
        return result.type or _FLOAT64_TYPE, result.message_definition


def _map_expression(
    expression: Expression, function: Callable[[Expression], Expression]
) -> Expression:
    """A copy with each part replaced by ``function(part)``, the inner ones first."""
    for child in expression.children():
        mapped = _map_expression(child, function)
        if mapped is not child:
            expression = expression.replace_child(child, mapped)
    return function(expression)


def _is_empty(value: Any) -> bool:
    return value is None or value is _MISSING or (isinstance(value, Selection) and not value)


def _split_reducers(
    expression: Expression,
) -> Iterator[tuple[Expression, Sequence[PathSegment]]]:
    """``x.max().abs()`` as ``x`` and ``[max(), abs()]``, for each such function."""
    if not isinstance(expression, (PathRef, Steps)):
        return
    for index, segment in enumerate(expression.segments):
        if isinstance(segment, MathModifier) and segment.is_number_reducer:
            before = replace(expression, segments=expression.segments[:index])
            yield before, expression.segments[index:]


@dataclass
class ExpressionFilter(FilterExpression):
    """A condition of fields and functions of the element, or one of them alone as a truth test.

    Its paths start at the element: ``{.norm() < 20}``, ``{t - t.min() < 0.1}``, ``{is_active}``.
    """

    expression: Expression

    def evaluate(self, obj: Any, variables: MessagePathVariables) -> bool:
        result = self.expression.evaluate(obj, variables)
        is_list = isinstance(result, _ARRAY_TYPES)
        if result is None or result is _MISSING or (is_list and self.expression.is_condition):
            raise FieldResolutionError("The filter has no value to test")
        if isinstance(result, (bool, str)):
            return bool(result)
        return _truth(result) is not False

    @property
    def uses_list(self) -> bool:
        found = False

        def visit(part: Expression) -> Expression:
            nonlocal found
            found = found or any(True for _ in _split_reducers(part))
            return part

        _map_expression(self.expression, visit)
        return found

    def bind(self, values: Any, variables: MessagePathVariables) -> FilterExpression:
        def reduce(part: Expression) -> Expression:
            for inner, (reducer, *steps) in _split_reducers(part):
                numbers = [inner.evaluate(value, variables) for value in values]
                numbers = [each for each in numbers if not _is_empty(each)]
                # Otherwise each element has a list of its own
                if numbers and all(map(_is_number, numbers)):
                    return Steps(Literal(reducer.apply(numbers, variables)), steps)
            return part

        return ExpressionFilter(_map_expression(self.expression, reduce))

    def validate(self, element: ResolvedType, all_definitions: Definitions) -> None:
        def reduce(part: Expression) -> Expression:
            for inner, (_, *steps) in _split_reducers(part):
                try:
                    source = inner.resolve(element, all_definitions)
                except ValidationError:  # Raised again below, unless it is compared with null
                    return part
                is_number = source.type is not None and _value_family(source.type) == "number"
                if is_number and not source.is_selection:
                    return Steps(Literal(0.0), steps)
            return part

        _map_expression(self.expression, reduce).resolve(element, all_definitions)
