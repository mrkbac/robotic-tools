import array
import contextlib
import dataclasses
import difflib
import functools
import itertools
import math
import operator as operator_functions
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, TypeAlias, cast

from ros_parser._lark_standalone_runtime import LarkError
from ros_parser.models import MessageDefinition, PrimitiveValue, Type


class MessagePathError(Exception):
    """Exception raised when message path operations fail."""


class MessagePathSyntaxError(MessagePathError, LarkError):
    """Exception raised when a message path cannot be parsed."""


class MessagePathUsageError(MessagePathError):
    """Exception raised when a path is wrong for every message, e.g. without a variable's value."""


class FieldResolutionError(MessagePathError):
    """Exception raised when a field path cannot be resolved on an object."""


class IncomparableError(FieldResolutionError):
    """Exception raised when two values cannot be compared, such as a text and a number."""


class ValidationError(Exception):
    """Error raised when a message path is invalid for a given message definition."""


# Sentinel for "attribute absent" so field access can avoid try/except getattr.
_MISSING = object()

# Types treated as numeric arrays for element-wise math modifiers. ``str`` is
# intentionally excluded; decoded numeric arrays are ``memoryview``/``bytes``.
_ARRAY_TYPES = (list, tuple, memoryview, bytearray, bytes, array.array)

_FIELD_PATH_NAME_RE = re.compile(r"`((?:[^`]|``)+)`|[^.`]+")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lookup_field(obj: Any, name: str) -> Any:
    """Resolve a field by dict key or attribute, returning ``_MISSING`` if absent.

    The branch order is correctness-critical, not just a fast path:

    1. plain ``dict`` — subscript (collision-safe for keys named like dict methods);
    2. dataclass — attribute access, skipping the ``Mapping`` ABC ``isinstance`` cost
       (decoded ROS messages are slotted dataclasses, the hot case);
    3. any other ``Mapping`` — subscript *before* attribute access, so a key that
       shadows a method name (e.g. ``keys``/``items``) yields the value, not the
       bound method;
    4. any other object — attribute access.
    """
    if type(obj) is dict:
        return cast("dict[str, Any]", obj)[name] if name in obj else _MISSING
    if getattr(type(obj), "__dataclass_fields__", None) is not None:
        return getattr(obj, name, _MISSING)
    if isinstance(obj, Mapping):
        return cast("Mapping[str, Any]", obj)[name] if name in obj else _MISSING
    return getattr(obj, name, _MISSING)


def _to_float(value: float) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def divide(dividend: float, divisor: float) -> float:
    """Divide like IEEE 754: by zero it is infinite, or NaN for 0 / 0."""
    dividend, divisor = _to_float(dividend), _to_float(divisor)
    if divisor != 0:
        return dividend / divisor
    if dividend == 0 or math.isnan(dividend):
        return math.nan
    return math.copysign(math.inf, dividend) * math.copysign(1, divisor)


def _split_field_path(field_path: str) -> tuple[str, ...]:
    """Names in a path like ``a.b``; backticks enclose names with other characters."""
    if "`" not in field_path:
        return tuple(field_path.split("."))
    return tuple(
        match[1].replace("``", "`") if match[1] is not None else match[0]
        for match in _FIELD_PATH_NAME_RE.finditer(field_path)
    )


def _available_fields(obj: object) -> list[str]:
    """Best-effort list of field/key names on an object, for error suggestions."""
    dataclass_fields = getattr(type(obj), "__dataclass_fields__", None)
    if dataclass_fields is not None:
        return list(dataclass_fields)
    if isinstance(obj, Mapping):
        return [str(key) for key in obj]
    return []


def _field_not_found_message(obj: object, name: str) -> str:
    """Build a 'field not found' message with a 'did you mean' hint when possible."""
    base = f"Field '{name}' not found on object of type '{type(obj).__name__}'"
    available = _available_fields(obj)
    if not available:
        return base
    close = difflib.get_close_matches(name, available, n=1)
    if close:
        return f"{base}. Did you mean '{close[0]}'?"
    return f"{base}. Available fields: {', '.join(available)}"


class ComparisonOperator(Enum):
    EQUAL = "=="
    NOT_EQUAL = "!="
    LESS_THAN = "<"
    LESS_THAN_OR_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="


@dataclass
class Variable:
    name: str


MessagePathVariable: TypeAlias = bool | int | float | str
MessagePathVariables: TypeAlias = Mapping[str, MessagePathVariable]
_VariableStore: TypeAlias = MessagePathVariables
_EMPTY_VARIABLES: MessagePathVariables = {}


def _resolve_variable(variable: Variable, variables: _VariableStore) -> MessagePathVariable:
    try:
        return variables[variable.name]
    except KeyError as exc:
        raise MessagePathUsageError(f"Variable '${variable.name}' was not provided") from exc


def _resolve_integer_variable(variable: Variable, variables: _VariableStore) -> int:
    value = _resolve_variable(variable, variables)
    if type(value) is not int:
        raise MessagePathUsageError(f"Variable '${variable.name}' must be an integer")
    return value


def _resolve_numeric_variable(variable: Variable, variables: _VariableStore) -> int | float:
    value = _resolve_variable(variable, variables)
    if type(value) not in (int, float):
        raise MessagePathUsageError(f"Variable '${variable.name}' must be numeric")
    return cast("int | float", value)


class Action(ABC):
    @property
    def is_condition(self) -> bool:
        """Whether the result is true or false."""
        return False

    @abstractmethod
    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """Apply this action to an object."""

    @abstractmethod
    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate this action against a schema and return the resulting type.

        Args:
            current_type: The current type before applying this action
            current_msgdef: The current message definition (if complex type)
            all_definitions: Dict of all message definitions for resolving types

        Returns:
            Tuple of (resulting_type, resulting_msgdef) after applying this action

        Raises:
            ValidationError: If this action is invalid for the current type
        """


@dataclass
class FieldAccess(Action):
    field_name: str

    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """Access a field, mapping element-wise over a list/tuple.

        After a slice or filter yields a sequence, ``.field`` reads that field
        from each element (Foxglove semantics), so ``arr[:].x`` and
        ``arr{f}.x`` return a list of the values.
        """
        obj_type = type(obj)
        if obj_type is list or obj_type is tuple:
            return [self.apply(item, variables) for item in obj]
        name = self.field_name
        value = _lookup_field(obj, name)
        if value is not _MISSING:
            return value
        raise MessagePathError(_field_not_found_message(obj, name))

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate field access and return the field's type."""

        # Cannot access fields on primitives
        if current_type.is_primitive:
            raise ValidationError(
                f"Cannot access field '{self.field_name}' on primitive type '{current_type}'"
            )

        # Cannot access fields on arrays directly - need to index/slice first
        if current_type.is_array:
            raise ValidationError(
                f"Cannot access field '{self.field_name}' on array type '{current_type}'. "
                "Use array indexing or slicing first"
            )

        # Get the message definition if we don't already have it
        if current_msgdef is None:
            current_msgdef = _get_message_definition(current_type, all_definitions)

        # Find the field
        field = next((f for f in current_msgdef.fields if f.name == self.field_name), None)
        if not field:
            available = [f.name for f in current_msgdef.fields]
            raise ValidationError(
                f"Field '{self.field_name}' not found in message '{current_type}'. "
                f"Available fields: {', '.join(available) if available else 'none'}"
            )

        # Return the field's type and its message definition if it's complex
        field_msgdef = None
        if not field.type.is_primitive and not field.type.is_array:
            # It's a complex type, try to get its definition.
            # ValidationError is suppressed because the type may reference an external
            # message that isn't in all_definitions - this is valid for partial validation
            # (e.g., when validating paths without all dependencies loaded).
            with contextlib.suppress(ValidationError):
                field_msgdef = _get_message_definition(field.type, all_definitions)

        return field.type, field_msgdef


@dataclass
class ArrayIndex(Action):
    index: int | Variable

    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """Index into a sequence (list, tuple, str) by position."""
        idx = (
            _resolve_integer_variable(self.index, variables)
            if isinstance(self.index, Variable)
            else self.index
        )

        if not isinstance(obj, Sequence):
            obj_type = type(obj).__name__
            raise MessagePathError(
                f"ArrayIndex can only be applied to sequences (list, tuple, str), got '{obj_type}'"
            )

        try:
            return obj[idx]
        except IndexError as e:
            raise MessagePathError(
                f"Index {idx} out of range for sequence of length {len(obj)}"
            ) from e

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",  # noqa: ARG002
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate array index and return the element type."""

        if not current_type.is_array:
            raise ValidationError(f"Cannot apply array index to non-array type '{current_type}'")

        # Return element type (unwrap array)
        element_type = _element_type(current_type)

        # Get message definition if it's a complex type.
        # ValidationError is suppressed because the element type may reference an external
        # message not in all_definitions - this allows partial validation without all deps.
        element_msgdef = None
        if not element_type.is_primitive:
            with contextlib.suppress(ValidationError):
                element_msgdef = _get_message_definition(element_type, all_definitions)

        return element_type, element_msgdef


@dataclass
class ArraySlice(Action):
    start: int | Variable | None
    end: int | Variable | None

    @property
    def is_single(self) -> bool:
        """Whether both ends are the same, as in ``[2:2]`` or ``[$i:$i]``."""
        return (self.start or 0) == self.end

    def single_index(self, variables: _VariableStore) -> int | None:
        """The index of a slice with equal ends, which selects one value and not several."""
        start, end = (
            _resolve_integer_variable(bound, variables) if isinstance(bound, Variable) else bound
            for bound in (self.start, self.end)
        )
        return end if (start or 0) == end else None

    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """
        Slice a sequence with INCLUSIVE end index (per Foxglove spec).

        Unlike Python slicing where [1:3] returns indices 1 and 2,
        the Foxglove spec requires [1:3] to return indices 1, 2, and 3.
        """
        start_idx = (
            _resolve_integer_variable(self.start, variables)
            if isinstance(self.start, Variable)
            else self.start
        )
        end_idx = (
            _resolve_integer_variable(self.end, variables)
            if isinstance(self.end, Variable)
            else self.end
        )

        if not isinstance(obj, Sequence):
            obj_type = type(obj).__name__
            raise MessagePathError(
                f"ArraySlice can only be applied to sequences (list, tuple, str), got '{obj_type}'"
            )

        # Convert to inclusive end index for Foxglove spec compliance
        # Python slicing is exclusive, but Foxglove spec is inclusive
        if end_idx is not None:
            # For negative indices like -1 (last element), convert to None to include it
            # For all other indices (positive or negative), add 1 to make it inclusive
            end_idx = None if end_idx == -1 else end_idx + 1

        try:
            return obj[start_idx:end_idx]
        except IndexError as e:
            raise MessagePathError(
                f"Slice [{start_idx}:{end_idx}] out of range for sequence of length {len(obj)}"
            ) from e

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],  # noqa: ARG002
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate array slice and return the array type (slices preserve array type)."""
        if not current_type.is_array:
            raise ValidationError(f"Cannot apply array slice to non-array type '{current_type}'")

        # For slices, the result is still an array (same type as input)
        # No need to look up message definition as it's the same as current
        return current_type, current_msgdef


@dataclass
class FilterFieldRef:
    """A reference to a field path used as a value in filter comparisons (cross-field)."""

    field_path: str
    _parts: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _constant_value: PrimitiveValue | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _is_constant: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._parts = _split_field_path(self.field_path)

    def resolve(self, obj: Any) -> Any:
        """Resolve the field path against an object."""
        if self._is_constant:
            return self._constant_value
        return _resolve_parts(obj, self._parts)

    def bind_constant(self, value: PrimitiveValue) -> None:
        """Resolve this ambiguous bare identifier as a schema enum constant."""
        self._constant_value = value
        self._is_constant = True

    def bind_field(self) -> None:
        """Resolve this identifier as a cross-field reference."""
        self._constant_value = None
        self._is_constant = False


FilterValue = int | float | str | bool | Variable | FilterFieldRef | None
CurrentFilterValue = int | float | str | bool | Variable | None


@dataclass
class ModifierFieldRef:
    """A field path resolved against the object entering an object modifier."""

    field_path: str
    _parts: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._parts = _split_field_path(self.field_path)

    def resolve(self, obj: Any) -> Any:
        """Resolve the field path against the modifier input object."""
        return _resolve_parts(obj, self._parts)


ModifierArgument: TypeAlias = int | float | str | bool | Variable | ModifierFieldRef | None


def _resolve_parts(obj: Any, parts: tuple[str, ...]) -> Any:
    """Extract a value by walking pre-split field-path parts (e.g. ('pose', 'x'))."""
    value = obj
    for part in parts:
        nxt = _lookup_field(value, part)
        if nxt is _MISSING:
            raise FieldResolutionError(_field_not_found_message(value, part))
        value = nxt
    return value


def _resolve_field_path(obj: Any, field_path: str) -> Any:
    """Extract field value from a dotted field path (e.g. 'pose.x')."""
    return _resolve_parts(obj, _split_field_path(field_path))


def _resolve_filter_value(val: FilterValue, obj: Any, variables: _VariableStore) -> Any:
    """Resolve a filter value to a concrete value for comparison."""
    if isinstance(val, Variable):
        return _resolve_variable(val, variables)
    if isinstance(val, FilterFieldRef):
        return val.resolve(obj)
    return val


def _compare(left: Any, operator: ComparisonOperator, right: Any) -> bool:
    """Compare two numbers, two texts or two booleans, as FoxQL does.

    Everything is comparable with null, which only equals a null or missing value.
    """
    function = _COMPARISON_FUNCTIONS.get(operator)
    if function is None:
        raise MessagePathError(f"Unsupported comparison operator: {operator}")
    if type(left) in _PLAIN_NUMBER_TYPES and type(right) in _PLAIN_NUMBER_TYPES:  # Fast path
        return function(left, right)
    is_equality = operator in (ComparisonOperator.EQUAL, ComparisonOperator.NOT_EQUAL)
    if right is None and is_equality:
        return (left is None) == (operator == ComparisonOperator.EQUAL)
    if not (
        (_is_number(left) and _is_number(right))
        or (isinstance(left, str) and isinstance(right, str))
        or (isinstance(left, bool) and isinstance(right, bool) and is_equality)
    ):
        raise IncomparableError(
            f"Cannot compare {type(left).__name__} with {type(right).__name__} "
            f"using operator {operator.value}"
        )
    return bool(function(left, right))


_PLAIN_NUMBER_TYPES = frozenset((int, float))

_COMPARISON_FUNCTIONS: dict[ComparisonOperator, Callable[[Any, Any], Any]] = {
    ComparisonOperator.EQUAL: operator_functions.eq,
    ComparisonOperator.NOT_EQUAL: operator_functions.ne,
    ComparisonOperator.LESS_THAN: operator_functions.lt,
    ComparisonOperator.LESS_THAN_OR_EQUAL: operator_functions.le,
    ComparisonOperator.GREATER_THAN: operator_functions.gt,
    ComparisonOperator.GREATER_THAN_OR_EQUAL: operator_functions.ge,
}


def _is_one_of(value: Any, options: list[Any]) -> bool:
    def is_equal(option: Any) -> bool:
        try:
            return _compare(value, ComparisonOperator.EQUAL, option)
        except IncomparableError:
            return False

    return any(map(is_equal, options))


class FilterExpression(ABC):
    """Base class for filter expressions (used inside {})."""

    @abstractmethod
    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        """Evaluate this filter expression against an object."""

    @property
    def uses_list(self) -> bool:
        """Whether it has a function like ``x.max()``, which can be that of the whole list."""
        return False

    def bind(self, values: Any, variables: _VariableStore) -> "FilterExpression":  # noqa: ARG002
        """This expression with the numbers of the whole list filled in."""
        return self

    def validate(  # noqa: B027 - the other filters are checked by ``Filter``
        self,
        element: "ResolvedType",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> None:
        """Validate against the type of one element."""


@dataclass
class Comparison(FilterExpression):
    """A single comparison: field_path op value."""

    field_path: str
    operator: ComparisonOperator
    value: FilterValue
    _parts: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._parts = _split_field_path(self.field_path)

    @property
    def has_field_value(self) -> bool:
        """Whether it compares with another field."""
        return isinstance(self.value, FilterFieldRef)

    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        try:
            field_value = _resolve_parts(obj, self._parts)
        except FieldResolutionError:
            if self.value is not None:
                raise
            field_value = None
        compare_value = _resolve_filter_value(self.value, obj, variables)
        return _compare(field_value, self.operator, compare_value)


@dataclass
class CurrentValueComparison(FilterExpression):
    """A comparison against the current scalar or primitive sequence element."""

    operator: ComparisonOperator
    value: CurrentFilterValue

    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        compare_value = _resolve_filter_value(self.value, obj, variables)
        return _compare(obj, self.operator, compare_value)


@dataclass
class CurrentValueInExpression(FilterExpression):
    """A membership test against the current scalar or primitive sequence element."""

    values: list[CurrentFilterValue]

    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        resolved = [_resolve_filter_value(value, obj, variables) for value in self.values]
        return _is_one_of(obj, resolved)


@dataclass
class InExpression(FilterExpression):
    """Membership test: field_path in [val1, val2, ...]."""

    field_path: str
    values: list[FilterValue]
    _parts: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._parts = _split_field_path(self.field_path)

    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        field_value = _resolve_parts(obj, self._parts)
        resolved = [_resolve_filter_value(v, obj, variables) for v in self.values]
        return _is_one_of(field_value, resolved)


@dataclass
class CompoundFilter(FilterExpression):
    """Boolean combination of filter expressions."""

    op: Literal["and", "or", "not"]
    children: list[FilterExpression]

    def evaluate(self, obj: Any, variables: _VariableStore) -> bool:
        if self.op == "not":
            return not self.children[0].evaluate(obj, variables)
        # A child without a result only matters if none of the others decides
        is_deciding = self.op == "or"
        error: FieldResolutionError | None = None
        for child in self.children:
            try:
                if child.evaluate(obj, variables) is is_deciding:
                    return is_deciding
            except FieldResolutionError as exc:
                error = exc
        if error is not None:
            raise error
        return not is_deciding

    @property
    def uses_list(self) -> bool:
        return any(child.uses_list for child in self.children)

    def bind(self, values: Any, variables: _VariableStore) -> FilterExpression:
        return CompoundFilter(self.op, [child.bind(values, variables) for child in self.children])


@dataclass
class Filter(Action):
    expression: FilterExpression

    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """
        Filter a sequence or single object based on a filter expression.

        For sequences: Returns a new list with only matching items.
        For single objects: Returns the object if it matches, or None if it doesn't.
        """
        if not isinstance(obj, _ARRAY_TYPES):
            return obj if self.matches(obj, variables) else None
        bound = self.bind(obj, variables)
        return [item for item in obj if bound.matches(item, variables)]

    def bind(self, values: Any, variables: _VariableStore) -> "Filter":
        """This filter for elements of ``values``, which ``{x == x.max()}`` compares with."""
        if values is None or not self.expression.uses_list:
            return self
        return Filter(self.expression.bind(values, variables))

    def matches(self, obj: Any, variables: _VariableStore) -> bool:
        """Whether one object fulfills the expression."""
        try:
            return self.expression.evaluate(obj, variables)
        except FieldResolutionError:
            return False

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate filter operation and return the same type."""

        # Determine the type to validate the filter field path against
        validate_type = current_type
        validate_msgdef = current_msgdef

        # If it's an array, validate against the element type
        if current_type.is_array:
            validate_type = _element_type(current_type)
            validate_msgdef = None
            if not validate_type.is_primitive:
                with contextlib.suppress(ValidationError):
                    validate_msgdef = _get_message_definition(validate_type, all_definitions)

        # Validate all field paths in the expression
        self._validate_expression(self.expression, validate_type, validate_msgdef, all_definitions)

        # Filter returns the same type as input
        return current_type, current_msgdef

    def _validate_expression(
        self,
        expr: FilterExpression,
        validate_type: "Type",
        validate_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> None:
        """Recursively validate all field paths in a filter expression."""
        if isinstance(expr, Comparison):
            if expr.value is None:
                return  # A missing field equals null
            field_type, field_owner = _validate_field_path(
                expr.field_path, validate_type, validate_msgdef, all_definitions
            )
            _validate_comparable(field_type, expr.value)
            if isinstance(expr.value, FilterFieldRef):
                self._validate_filter_field_ref(
                    expr.value,
                    field_type,
                    field_owner,
                    validate_type,
                    validate_msgdef,
                    all_definitions,
                )
        elif isinstance(expr, (CurrentValueComparison, CurrentValueInExpression)):
            if not validate_type.is_primitive:
                raise ValidationError(
                    "current-value filter can only be applied to a primitive scalar "
                    f"or array of primitives, got '{validate_type}'"
                )
            if isinstance(expr, CurrentValueComparison):
                _validate_comparable(validate_type, expr.value)
        elif isinstance(expr, InExpression):
            field_type, field_owner = _validate_field_path(
                expr.field_path, validate_type, validate_msgdef, all_definitions
            )
            for val in expr.values:
                if isinstance(val, FilterFieldRef):
                    self._validate_filter_field_ref(
                        val,
                        field_type,
                        field_owner,
                        validate_type,
                        validate_msgdef,
                        all_definitions,
                    )
        elif isinstance(expr, CompoundFilter):
            for child in expr.children:
                self._validate_expression(child, validate_type, validate_msgdef, all_definitions)
        else:
            expr.validate(ResolvedType(validate_type, validate_msgdef), all_definitions)

    def _validate_filter_field_ref(
        self,
        ref: FilterFieldRef,
        compared_type: "Type",
        compared_owner: "MessageDefinition",
        validate_type: "Type",
        validate_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> None:
        """Resolve a bare identifier as a field reference or schema enum constant."""
        try:
            _validate_field_path(ref.field_path, validate_type, validate_msgdef, all_definitions)
        except ValidationError:
            constant = next(
                (
                    item
                    for item in compared_owner.constants
                    if item.name == ref.field_path
                    and item.type.type_name == compared_type.type_name
                ),
                None,
            )
            if "." in ref.field_path or constant is None:
                raise
            ref.bind_constant(constant.value)
        else:
            ref.bind_field()


def _value_family(type_: "Type") -> str | None:
    """What values of a type can be compared with: numbers, texts or booleans."""
    if type_.is_array:
        return None
    if type_.type_name in _NUMERIC_TYPE_NAMES:
        return "number"
    return {"bool": "boolean", "string": "text", "wstring": "text"}.get(type_.type_name)


def _validate_comparable(type_: "Type", value: FilterValue) -> None:
    """Reject a literal that no value of a type compares with, such as 1 for a boolean."""
    family = _value_family(type_)
    if family is None or value is None or isinstance(value, (Variable, FilterFieldRef)):
        return
    literal_family = (
        "boolean" if isinstance(value, bool) else "text" if isinstance(value, str) else "number"
    )
    if family != literal_family:
        hint = "; use true or false" if family == "boolean" else ""
        raise ValidationError(
            f"Cannot compare a {family} ('{type_}') with the {literal_family} {value!r}{hint}"
        )


def _element_type(type_: "Type") -> "Type":
    """Type of the elements of an array."""
    return dataclasses.replace(type_, is_array=False, array_size=None, is_upper_bound=False)


def _array_type(type_: "Type") -> "Type":
    """Type of an array with elements of a type."""
    return dataclasses.replace(type_, is_array=True, array_size=None, is_upper_bound=False)


# --- Math modifier framework -------------------------------------------------
# Each modifier registers its metadata (kind, input requirements, return type)
# right next to its implementation via the @modifier decorator, so the rules live
# with the consumer instead of in separate parallel tables.

_FLOAT64_TYPE = Type(type_name="float64", package_name=None)
_NUMERIC_TYPE_NAMES = {
    "byte",
    "char",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float32",
    "float64",
}


# How a modifier is dispatched/validated:
#   scalar     numeric in → numeric out, applied element-wise over arrays
#   object     operates on a whole message value (norm, rpy, to_sec, ...)
#   aggregate  numeric array in → one value out
#   value      anything in → None for what it does not support, never an error
ModifierKind = Literal["scalar", "object", "aggregate", "value"]


@dataclass(frozen=True)
class _Modifier:
    """How a math modifier is dispatched and validated."""

    func: Callable[..., Any]
    array_reducer: Callable[[Any], Any] | None = None
    argument_reducer: Callable[[list[int | float]], int | float] | None = None
    kind: ModifierKind = "scalar"
    requires_fields: tuple[str, ...] = ()
    requires_array: bool = False
    accepts_text: bool = False
    accepts_array: bool = False
    preserves_element_type: bool = False
    return_type: "Type | None" = None
    return_def: "MessageDefinition | None" = None
    min_args: int = 0
    max_args: int | None = None
    requires_numeric_array: bool = False
    numeric_fields: tuple[str, ...] = ()
    resolve_type: "Callable[[Type], Type | None] | None" = None


_MODIFIERS: dict[str, _Modifier] = {}


def modifier(
    name: str,
    *,
    kind: ModifierKind = "scalar",
    array_reducer: Callable[[Any], Any] | None = None,
    argument_reducer: Callable[[list[int | float]], int | float] | None = None,
    requires_fields: tuple[str, ...] = (),
    requires_array: bool = False,
    accepts_text: bool = False,
    accepts_array: bool = False,
    preserves_element_type: bool = False,
    return_type: "Type | None" = None,
    return_def: "MessageDefinition | None" = None,
    min_args: int = 0,
    max_args: int | None = None,
    requires_numeric_array: bool = False,
    numeric_fields: tuple[str, ...] = (),
    resolve_type: "Callable[[Type], Type | None] | None" = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a math modifier and its metadata, co-located with the function."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        _MODIFIERS[name] = _Modifier(
            func=func,
            array_reducer=array_reducer,
            argument_reducer=argument_reducer,
            kind=kind,
            requires_fields=requires_fields,
            requires_array=requires_array,
            accepts_text=accepts_text,
            accepts_array=accepts_array,
            preserves_element_type=preserves_element_type,
            return_type=return_type,
            return_def=return_def,
            min_args=min_args,
            max_args=max_args,
            requires_numeric_array=requires_numeric_array,
            numeric_fields=numeric_fields,
            resolve_type=resolve_type,
        )
        return func

    return decorator


@dataclass
class MathModifier(Action):
    """A function of a value: a call like ``.abs()``, or ``.@abs`` in the older spelling.

    On the values that a slice selects, a call runs for each of them, and the older spelling
    once for all. A call has no result for values that it does not support.
    """

    operation: str
    arguments: list[ModifierArgument]
    is_call: bool = False
    # After a slice, whether a list function takes each value or all; None without a schema
    takes_each: bool | None = field(default=None, init=False, repr=False, compare=False)

    def _spec(self) -> _Modifier:
        spec = _MODIFIERS.get(self.operation)
        if spec is None:
            raise MessagePathError(f"Unknown math modifier '{self.operation}'")
        return spec

    @property
    def is_condition(self) -> bool:
        """Whether the result is true or false."""
        return self.operation in _CONDITION_MODIFIERS

    @property
    def keeps_selection(self) -> bool:
        """Whether the older spelling maps over selected values instead of reducing them."""
        spec = self._spec()
        return spec.kind == "scalar" and (spec.array_reducer is None or bool(self.arguments))

    @property
    def is_number_reducer(self) -> bool:
        """Whether it makes one number of a list of numbers, like ``max()`` but not ``max(3)``."""
        spec = self._spec()
        return not self.arguments and (spec.array_reducer is not None or spec.kind == "aggregate")

    @property
    def is_list_function(self) -> bool:
        """Whether it is a call that makes one value of a list, such as ``length()``."""
        return self.is_call and _is_list_operation(self.operation, len(self.arguments))

    def bind_selection(
        self,
        element: "ResolvedType",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> "ResolvedType":
        """Find out from the schema if each selected value is taken, or all of them."""
        assert element.type is not None
        number = _value_family(element.type) == "number"
        self.takes_each = not (self.is_number_reducer and number)
        if self.takes_each:
            try:
                result = self.validate(element.type, element.message_definition, all_definitions)
            except ValidationError:
                self.takes_each = False
            else:
                return ResolvedType(*result, is_selection=True)
        result = self.validate(
            _array_type(element.type), element.message_definition, all_definitions
        )
        return ResolvedType(*result)

    def apply(self, obj: Any, variables: _VariableStore) -> Any:
        """Apply the operation to a value, or to each element of an array of numbers."""
        if not self.arguments:
            return self.apply_values(obj, self.arguments)
        takes_any = self._spec().kind == "value"
        resolve = _resolve_variable if takes_any else _resolve_numeric_variable
        arguments = [
            resolve(arg, variables) if isinstance(arg, Variable) else arg for arg in self.arguments
        ]
        return self.apply_values(obj, arguments)

    def apply_values(self, obj: Any, arguments: list[Any]) -> Any:
        """Apply the operation with the values of its variables."""
        spec = self._spec()
        if len(arguments) < spec.min_args:
            raise MessagePathUsageError(
                f"Math modifier '{self.operation}' requires at least {spec.min_args} argument"
                f"{'s' if spec.min_args != 1 else ''}"
            )
        if spec.max_args is not None and len(arguments) > spec.max_args:
            raise MessagePathUsageError(
                f"Math modifier '{self.operation}' accepts at most {spec.max_args} argument"
                f"{'s' if spec.max_args != 1 else ''}"
            )
        has_field_refs = any(isinstance(arg, ModifierFieldRef) for arg in arguments)
        if has_field_refs and spec.argument_reducer is None:
            raise MessagePathUsageError(
                f"Math modifier '{self.operation}' does not accept field references"
            )
        if spec.kind == "aggregate" and arguments and not has_field_refs:
            raise MessagePathUsageError(
                f"Aggregate modifier '{self.operation}' does not accept arguments"
            )
        try:
            return self._apply_resolved(spec, obj, arguments, has_field_refs=has_field_refs)
        except MessagePathError:
            if self.is_call:
                return None
            raise

    def _apply_resolved(
        self, spec: _Modifier, obj: Any, arguments: list[Any], *, has_field_refs: bool
    ) -> Any:
        if spec.kind == "value":
            return spec.func(obj, *arguments)

        resolved_args: list[int | float] = []
        for argument in arguments:
            value = argument.resolve(obj) if isinstance(argument, ModifierFieldRef) else argument
            if not _is_number(value):
                name = (
                    f"Field reference '{argument.field_path}'"
                    if isinstance(argument, ModifierFieldRef)
                    else f"Argument of '{self.operation}'"
                )
                raise MessagePathError(f"{name} must be numeric, got {type(value).__name__}")
            resolved_args.append(value)

        if has_field_refs:
            assert spec.argument_reducer is not None
            try:
                return spec.argument_reducer(resolved_args)
            except Exception as exc:
                raise MessagePathError(f"Error in '{self.operation}': {exc!s}") from exc

        if spec.array_reducer is not None and not arguments and isinstance(obj, _ARRAY_TYPES):
            try:
                return spec.array_reducer(obj)
            except MessagePathError:
                raise
            except Exception as exc:
                raise MessagePathError(f"Error in '{self.operation}': {exc!s}") from exc

        # Functions of a whole value, such as a vector
        if spec.kind != "scalar":
            try:
                return spec.func(obj, *resolved_args)
            except MessagePathError:
                raise
            except Exception as exc:
                raise MessagePathError(f"Error in '{self.operation}': {exc!s}") from exc

        # Element-wise over numeric arrays. Decoded numeric arrays are memoryview
        # (e.g. float64[]) or bytes (uint8[]); also accept list/tuple/array/bytearray.
        if isinstance(obj, _ARRAY_TYPES):
            result = [self._apply_scalar(item, resolved_args, spec) for item in obj]
            return tuple(result) if isinstance(obj, tuple) else result
        return self._apply_scalar(obj, resolved_args, spec)

    def _apply_scalar(self, value: Any, args: list[int | float], spec: _Modifier) -> int | float:
        """Apply a function to one number. Like in JavaScript, math without a result is NaN."""
        if not _is_number(value):
            raise MessagePathError(
                f"Math modifier '{self.operation}' can only be applied to numeric types, "
                f"got {type(value).__name__}"
            )
        try:
            return spec.func(value, *args)
        except ValueError:
            return math.nan
        except OverflowError:
            return math.inf

    def _validate_object_function_input(
        self, spec: _Modifier, current_type: "Type", current_msgdef: "MessageDefinition | None"
    ) -> None:
        """Validate the input type/shape for an object-level math function."""
        op = self.operation
        if spec.accepts_text and _value_family(current_type) == "text":
            return
        if spec.requires_array:
            if not current_type.is_array:
                raise ValidationError(
                    f"Math modifier '{op}' requires an array, got '{current_type}'"
                )
            if spec.requires_numeric_array and (
                not current_type.is_primitive or current_type.type_name not in _NUMERIC_TYPE_NAMES
            ):
                raise ValidationError(
                    f"Math modifier '{op}' requires a numeric array, got '{current_type}'"
                )
            return
        if current_type.is_array:
            if spec.accepts_array:
                if (
                    not current_type.is_primitive
                    or current_type.type_name not in _NUMERIC_TYPE_NAMES
                ):
                    raise ValidationError(
                        f"Math modifier '{op}' requires a numeric array, got '{current_type}'"
                    )
                return
            raise ValidationError(
                f"Math modifier '{op}' cannot be applied to array type '{current_type}'"
            )
        # rpy/quat/to_sec/to_nsec and object-form norm need a message with known fields
        required = spec.requires_fields
        if current_type.is_primitive:
            raise ValidationError(
                f"Math modifier '{op}' requires a message with fields {', '.join(required)}, "
                f"got primitive '{current_type.type_name}'"
            )
        # Field presence is only checkable when the definition is available
        # (external types are validated leniently elsewhere in this module).
        if current_msgdef is not None:
            available = {f.name for f in current_msgdef.fields}
            missing = [name for name in required if name not in available]
            if missing:
                raise ValidationError(
                    f"Math modifier '{op}' requires fields {', '.join(required)}; "
                    f"'{current_type}' is missing {', '.join(missing)}"
                )
            for field_name in spec.numeric_fields:
                field = next((f for f in current_msgdef.fields if f.name == field_name), None)
                if field is None:
                    continue
                if (
                    field.type.is_array
                    or not field.type.is_primitive
                    or field.type.type_name not in _NUMERIC_TYPE_NAMES
                ):
                    raise ValidationError(
                        f"Math modifier '{op}' requires numeric fields; "
                        f"'{field_name}' has type '{field.type}'"
                    )

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate that the math modifier can be applied to the current type."""
        spec = _MODIFIERS.get(self.operation)
        if spec is None:
            raise ValidationError(f"Unknown math modifier '{self.operation}'")

        if len(self.arguments) < spec.min_args:
            raise ValidationError(
                f"Math modifier '{self.operation}' requires at least {spec.min_args} argument"
                f"{'s' if spec.min_args != 1 else ''}"
            )
        if spec.max_args is not None and len(self.arguments) > spec.max_args:
            raise ValidationError(
                f"Math modifier '{self.operation}' accepts at most {spec.max_args} argument"
                f"{'s' if spec.max_args != 1 else ''}"
            )

        field_refs = [arg for arg in self.arguments if isinstance(arg, ModifierFieldRef)]
        if field_refs and spec.argument_reducer is None:
            raise ValidationError(
                f"Math modifier '{self.operation}' does not accept field references"
            )
        for ref in field_refs:
            field_type, _ = _validate_field_path(
                ref.field_path,
                current_type,
                current_msgdef,
                all_definitions,
                context=f"modifier '{self.operation}' argument",
            )
            if (
                field_type.is_array
                or not field_type.is_primitive
                or field_type.type_name not in _NUMERIC_TYPE_NAMES
            ):
                raise ValidationError(
                    f"Field reference '{ref.field_path}' in modifier '{self.operation}' "
                    f"must resolve to a numeric primitive, got '{field_type}'"
                )
        if field_refs:
            return _FLOAT64_TYPE, None

        if spec.kind == "value":
            assert spec.resolve_type is not None
            value_type = spec.resolve_type(current_type)
            if value_type is None:
                raise ValidationError(
                    f"Math modifier '{self.operation}' cannot be applied to '{current_type}'"
                )
            return value_type, spec.return_def

        if spec.array_reducer is not None and not self.arguments and current_type.is_array:
            if not current_type.is_primitive or current_type.type_name not in _NUMERIC_TYPE_NAMES:
                raise ValidationError(
                    f"Math modifier '{self.operation}' requires a numeric array, "
                    f"got '{current_type}'"
                )
            if spec.preserves_element_type:
                return (
                    _element_type(current_type),
                    None,
                )
            return spec.return_type or _FLOAT64_TYPE, None

        if spec.kind == "aggregate":
            if self.arguments:
                raise ValidationError(
                    f"Aggregate modifier '{self.operation}' does not accept arguments"
                )
            if (
                not current_type.is_array
                or not current_type.is_primitive
                or current_type.type_name not in _NUMERIC_TYPE_NAMES
            ):
                raise ValidationError(
                    f"Aggregate modifier '{self.operation}' requires a numeric array, "
                    f"got '{current_type}'"
                )
            if spec.preserves_element_type:
                return (
                    _element_type(current_type),
                    None,
                )
            return spec.return_type or _FLOAT64_TYPE, None

        # Math operations work on both single numeric values and arrays of numeric values
        working_type = current_type

        # If it's an array, check the element type
        if current_type.is_array:
            working_type = _element_type(current_type)

        # Object-level functions require specific input shapes (not any scalar).
        if spec.kind == "object":
            self._validate_object_function_input(spec, current_type, current_msgdef)
            if spec.return_def is not None:
                result_type = Type(type_name=spec.return_def.name or "unknown", package_name=None)
                return result_type, spec.return_def
            return spec.return_type or _FLOAT64_TYPE, None

        # Check if the base type is numeric
        if not working_type.is_primitive:
            raise ValidationError(
                f"Math modifier '{self.operation}' can only be applied to numeric types, "
                f"got complex type '{working_type}'"
            )

        # Check if it's a numeric primitive (int, float, double, etc.)
        if working_type.type_name not in _NUMERIC_TYPE_NAMES:
            raise ValidationError(
                f"Math modifier '{self.operation}' can only be applied to numeric types, "
                f"got '{working_type.type_name}'"
            )

        # Math modifiers preserve the type (single value -> single value, array -> array)
        return current_type, current_msgdef


@functools.cache
def _is_list_operation(name: str, argument_count: int) -> bool:
    try:
        result, _ = MathModifier(name, [0] * argument_count, is_call=True).validate(
            _array_type(_FLOAT64_TYPE), None, {}
        )
    except ValidationError:
        return False
    return not result.is_array


# Modifiers that give true or false
_CONDITION_MODIFIERS = {"bool", "contains", "starts_with", "ends_with"}

_STREAM_TRANSFORMS = {"delta", "derivative", "integral", "timedelta", "unchanged_for"}
_STREAM_REDUCERS = {
    "count",
    "min",
    "max",
    "sum",
    "mean",
    "rms",
    "variance",
    "stddev",
    "first",
    "last",
}


@dataclass
class StreamModifier(Action):
    """A stateful transform or reducer evaluated across messages."""

    operation: str

    def apply(self, obj: Any, variables: _VariableStore) -> Any:  # noqa: ARG002
        raise MessagePathError(
            f"Stream modifier '@@{self.operation}' requires MessagePathEvaluator"
        )

    def validate(
        self,
        current_type: "Type",
        current_msgdef: "MessageDefinition | None",
        all_definitions: dict[str, "MessageDefinition"],  # noqa: ARG002
    ) -> tuple["Type", "MessageDefinition | None"]:
        if self.operation not in _STREAM_TRANSFORMS | _STREAM_REDUCERS:
            raise ValidationError(f"Unknown stream modifier '{self.operation}'")
        if self.operation == "count":
            return Type(type_name="int64", package_name=None), None
        if self.operation in {"first", "last"}:
            return current_type, current_msgdef
        if self.operation == "timedelta":
            if current_type.is_array:
                raise ValidationError(
                    f"Stream modifier '{self.operation}' requires one value per message, "
                    f"got '{current_type}'"
                )
            return _FLOAT64_TYPE, None
        if self.operation == "unchanged_for":
            if current_type.is_array or not current_type.is_primitive:
                raise ValidationError(
                    "Stream modifier 'unchanged_for' requires a primitive scalar, "
                    f"got '{current_type}'"
                )
            return _FLOAT64_TYPE, None
        if (
            current_type.is_array
            or not current_type.is_primitive
            or current_type.type_name not in _NUMERIC_TYPE_NAMES
        ):
            raise ValidationError(
                f"Stream modifier '{self.operation}' requires a numeric scalar, "
                f"got '{current_type}'"
            )
        if self.operation in {"min", "max"}:
            return current_type, current_msgdef
        return _FLOAT64_TYPE, None


PathSegment: TypeAlias = Action


@dataclass(frozen=True)
class ResolvedType:
    """What a part of a path gives for a schema."""

    # Of each value if a slice or filter selects several; None if it depends on a variable
    type: "Type | None"
    message_definition: "MessageDefinition | None" = None
    is_selection: bool = False


class Expression(ABC):
    """A part of a path that reads the whole message, like ``/a.x + /a.y``."""

    @abstractmethod
    def evaluate(self, message: Any, variables: _VariableStore) -> Any:
        """The value for a message: ``_MISSING`` without one, ``Selection`` for several."""

    @abstractmethod
    def resolve(
        self, message: ResolvedType, all_definitions: dict[str, "MessageDefinition"]
    ) -> ResolvedType:
        """Validate against the schema of a message and return the resulting type."""

    def children(self) -> Sequence["Expression"]:
        """The expressions that this one combines."""
        return ()

    def replace_child(
        self,
        child: "Expression",  # noqa: ARG002
        replacement: "Expression",  # noqa: ARG002
    ) -> "Expression":
        """A copy with another expression in the place of one of ``children()``."""
        return self

    def paths(self) -> Iterator[Any]:
        """All parts that read a topic."""
        for child in self.children():
            yield from child.paths()

    def has_stream(self) -> bool:
        """Whether a part needs more than one message."""
        return any(child.has_stream() for child in self.children())

    @property
    def is_condition(self) -> bool:
        """Whether the result is true or false."""
        return False


class Selection(list[Any]):
    """The values that a slice or filter selects, with ``_MISSING`` where one has no result."""


def apply_segments(
    value: Any,
    segments: Sequence[Action],
    variables: _VariableStore,
    *,
    is_selection: bool = False,
    is_lenient: bool = False,
) -> tuple[Any, bool]:
    """Apply segments to a value, or to each value of a selection.

    Returns the result, which is ``_MISSING`` if there is none, and whether it is a selection.
    With ``is_lenient``, a selection keeps its gaps even if no value is left.
    """
    whole: Any = None  # The list that the filters after a slice compare with
    unfiltered: list[Any] | None = None  # What was selected before the filters left nothing
    position = 0
    while position < len(segments):
        segment = segments[position]
        position += 1
        source = value
        if type(segment) is FieldAccess and not is_selection and value is not None:  # Fast path
            if value is _MISSING:
                return _MISSING, False
            value = segment.apply(value, variables)
        elif isinstance(segment, Filter) and (is_selection or whole is not None):
            whole = value if whole is None else whole
            bound = segment.bind(whole, variables)
            if is_selection:
                value = [v for v in value if v is not _MISSING and bound.matches(v, variables)]
                unfiltered = unfiltered if value or unfiltered is not None else source
            else:
                value = None if value is _MISSING else bound.apply(value, variables)
                if value is None:
                    return _MISSING, False
            continue
        elif is_selection and isinstance(segment, MathModifier) and not segment.is_call:
            slots = value
            if isinstance(value, list) and any(v is _MISSING for v in value):
                value = [v for v in value if v is not _MISSING]
            has_gaps = value is not slots
            value = segment.apply(value, variables)
            if value is None:
                return _MISSING, False
            is_selection = segment.keeps_selection
            if is_selection and has_gaps:
                results = iter(value)
                value = [v if v is _MISSING else next(results) for v in slots]
        elif is_selection and isinstance(segment, MathModifier) and segment.is_list_function:
            value, is_selection, unfiltered = _apply_list_function(
                value, segment, variables, unfiltered
            )
        elif is_selection:
            steps = [segment]
            if isinstance(segment, (ArrayIndex, ArraySlice)):
                filters = list(
                    itertools.takewhile(lambda each: isinstance(each, Filter), segments[position:])
                )
                if any(isinstance(each, Filter) and each.expression.uses_list for each in filters):
                    # They compare with the list of each value
                    steps += filters
                    position += len(filters)
            has_filters = len(steps) > 1
            value = _apply_to_each(value, steps, variables, is_lenient=is_lenient or has_filters)
            if has_filters:
                value = [v for v in value if v is not _MISSING]
                if not value and unfiltered is None:
                    unfiltered = source
            if unfiltered is not None:
                unfiltered = _apply_to_each(unfiltered, steps[:1], variables, is_lenient=True)
        else:
            if value is _MISSING or (value is None and not _is_text_cast(segment)):
                return _MISSING, False
            if isinstance(segment, ArraySlice):
                index = segment.single_index(variables)
                is_selection = index is None
                if index is not None:
                    segment = ArrayIndex(index)
            value = segment.apply(value, variables)
            if value is None and not isinstance(segment, ArrayIndex):
                return _MISSING, False
            has_filtered = isinstance(segment, Filter) and isinstance(source, _ARRAY_TYPES)
            # A list in a list is filtered by its own elements
            has_element = is_selection or not isinstance(value, _ARRAY_TYPES)
            if has_filtered or (isinstance(segment, (ArrayIndex, ArraySlice)) and has_element):
                whole = source
                continue
        whole = None
    return value, is_selection


def _apply_list_function(
    values: list[Any],
    function: MathModifier,
    variables: _VariableStore,
    unfiltered: list[Any] | None,
) -> tuple[Any, bool, list[Any] | None]:
    """Apply a function like ``length()`` to each value that it fits, or else to all of them.

    If the filters before it left nothing, what they left out tells which one it is.
    """

    def is_present(value: Any) -> bool:
        return value is not None and value is not _MISSING

    def apply_to_each(inputs: list[Any]) -> list[Any]:
        results = [
            function.apply(value, variables)
            if is_present(value) and not (function.is_number_reducer and _is_number(value))
            else None
            for value in inputs
        ]
        return [_MISSING if result is None else result for result in results]

    results = apply_to_each(values)
    examples, example_results = values, results
    if unfiltered is not None:
        examples, example_results = unfiltered, apply_to_each(unfiltered)
    # The values come before the schema, as channels with other schemas can share a path
    takes_each = function.takes_each
    if any(map(is_present, example_results)):
        takes_each = True
    elif any(is_present(each) and not isinstance(each, (str, *_ARRAY_TYPES)) for each in examples):
        takes_each = False  # Numbers and messages have no function of a list
    elif takes_each is None:
        # Without any value it is not known what they would be, so there is no result
        takes_each = not any(map(is_present, examples))
    if takes_each:
        return results, True, None if unfiltered is None else example_results
    present = [value for value in values if is_present(value)]
    is_known = not values or function.takes_each is False
    result = function.apply(present, variables) if present or is_known else None
    return _MISSING if result is None else result, False, None


def _is_text_cast(segment: Action) -> bool:
    """``.string()`` is the only function of null."""
    return isinstance(segment, MathModifier) and segment.operation == "string"


def _apply_to_each(
    values: Any, segments: Sequence[Action], variables: _VariableStore, *, is_lenient: bool
) -> list[Any]:
    """Apply segments to each selected value; those without a result become ``_MISSING``."""
    results: list[Any] = []
    error: MessagePathError | None = None
    segment = segments[0]
    is_simple = len(segments) == 1 and isinstance(segment, (FieldAccess, MathModifier))
    for value in values:
        try:
            if is_simple and value is not None and value is not _MISSING:  # Fast path
                result = segment.apply(value, variables)
                is_gap = result is None and not isinstance(segment, FieldAccess)
                results.append(_MISSING if is_gap else result)
                continue
            result, is_selection = apply_segments(value, segments, variables)
        except MessagePathUsageError:
            raise
        except MessagePathError as exc:
            error = error or exc
            results.append(_MISSING)
            continue
        if is_selection:
            results.extend(result)
        else:
            results.append(result)
    if error is not None and not is_lenient and all(result is _MISSING for result in results):
        raise error
    return results


def resolve_segments(
    source: ResolvedType,
    segments: Sequence[Action],
    all_definitions: dict[str, "MessageDefinition"],
) -> ResolvedType:
    """Validate segments after a value of a known type."""
    current, definition, is_selection = source.type, source.message_definition, source.is_selection
    is_filtered = False  # An array after a filter: fields are those of its elements
    for segment in segments:
        if current is None:
            return ResolvedType(None)
        if is_selection and isinstance(segment, MathModifier) and not segment.is_call:
            current, definition = segment.validate(
                _array_type(current), definition, all_definitions
            )
            is_selection = segment.keeps_selection
            if is_selection:
                current = _element_type(current)
            continue
        if is_selection and isinstance(segment, MathModifier) and segment.is_list_function:
            result = segment.bind_selection(ResolvedType(current, definition), all_definitions)
            current, definition = result.type, result.message_definition
            is_selection = result.is_selection
            continue
        if is_filtered and current.is_array and isinstance(segment, FieldAccess):
            current, _ = segment.validate(_element_type(current), None, all_definitions)
            current, definition = _array_type(current), None
            continue
        is_array = current.is_array
        current, definition = segment.validate(current, definition, all_definitions)
        if isinstance(segment, ArraySlice):
            is_selection = is_selection or not segment.is_single
            current = _element_type(current)
        elif isinstance(segment, Filter) and is_array:
            is_filtered = True
    return ResolvedType(current, definition, is_selection)


@dataclass
class MessagePath:
    """A path to values of a topic's messages, or an expression over such paths.

    ``segments`` are applied to the message, or to the result of ``root`` if there is one. The
    topic is empty for an expression without one, such as ``2 * 4``.
    """

    topic: str
    segments: Sequence[PathSegment]
    root: Expression | None = None

    @property
    def has_stream(self) -> bool:
        """Whether this path contains cross-message evaluation."""
        return any(isinstance(segment, StreamModifier) for segment in self.segments)

    @property
    def has_stream_reducer(self) -> bool:
        """Whether this path aggregates the whole stream into one final value."""
        return any(
            isinstance(segment, StreamModifier) and segment.operation in _STREAM_REDUCERS
            for segment in self.segments
        )

    @property
    def is_condition(self) -> bool:
        """Whether this is a comparison or the like, which gives true or false."""
        if not self.segments:
            return self.root is not None and self.root.is_condition
        return self.segments[-1].is_condition

    def apply(self, obj: Any, variables: MessagePathVariables | None = None) -> Any:
        """
        Apply the message path to an object.

        Args:
            obj: The object to apply the message path to
            variables: Optional dictionary of variable values for substitution

        Returns:
            The result, a list if a slice or filter selects several values, or None without one

        Raises:
            MessagePathError: If any segment fails to apply
        """
        if variables is None:
            variables = _EMPTY_VARIABLES
        if self.root is not None:
            obj = self.root.evaluate(obj, variables)
        result, is_selection = apply_segments(
            obj, self.segments, variables, is_selection=isinstance(obj, Selection)
        )
        if result is _MISSING:
            return None
        if is_selection and isinstance(result, list):
            return [value for value in result if value is not _MISSING]
        return result

    def validate(
        self,
        message_def: "MessageDefinition",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> None:
        """Validate that this message path is valid for a given message definition.

        Args:
            message_def: Root message definition for the topic
            all_definitions: Dict of all message definitions for resolving complex types

        Raises:
            ValidationError: If the path is invalid with detailed error message
        """
        self.resolve_type(message_def, all_definitions)

    def resolve_type(
        self,
        message_def: "MessageDefinition",
        all_definitions: dict[str, "MessageDefinition"],
    ) -> tuple["Type", "MessageDefinition | None"]:
        """Validate this path and return its resulting type and message definition.

        What depends on the type of a variable counts as a float64.
        """
        # Start with a pseudo-type representing the root message
        source = ResolvedType(
            Type(
                type_name=message_def.name.split("/")[-1] if message_def.name else "Message",
                package_name=_extract_package_name(message_def.name) if message_def.name else None,
            ),
            message_def,
        )
        if self.root is not None:
            source = self.root.resolve(source, all_definitions)
        result = resolve_segments(source, self.segments, all_definitions)
        result_type = result.type or _FLOAT64_TYPE
        return (
            _array_type(result_type) if result.is_selection else result_type,
            result.message_definition,
        )


def _validate_field_path(
    field_path: str,
    validate_type: "Type",
    validate_msgdef: "MessageDefinition | None",
    all_definitions: dict[str, "MessageDefinition"],
    *,
    context: str = "filter",
) -> tuple["Type", "MessageDefinition"]:
    """Validate a field path against a type schema."""
    field_parts = _split_field_path(field_path)
    working_type = validate_type
    working_msgdef = validate_msgdef
    owner_msgdef: MessageDefinition | None = None

    for part in field_parts:
        if working_type.is_primitive:
            raise ValidationError(
                f"Cannot access field '{part}' on primitive type '{working_type}' "
                f"in {context} field path '{field_path}'"
            )

        if working_type.is_array:
            raise ValidationError(
                f"Cannot access field '{part}' on array type '{working_type}' "
                f"in {context} field path '{field_path}'. "
                "Nested array filtering is not supported"
            )

        if working_msgdef is None:
            working_msgdef = _get_message_definition(working_type, all_definitions)

        owner_msgdef = working_msgdef

        field = next((f for f in working_msgdef.fields if f.name == part), None)
        if not field:
            available = [f.name for f in working_msgdef.fields]
            raise ValidationError(
                f"Field '{part}' not found in message '{working_type}' "
                f"in {context} field path '{field_path}'. "
                f"Available fields: {', '.join(available) if available else 'none'}"
            )

        working_type = field.type
        working_msgdef = None
        if not working_type.is_primitive and not working_type.is_array:
            with contextlib.suppress(ValidationError):
                working_msgdef = _get_message_definition(working_type, all_definitions)

    assert owner_msgdef is not None
    return working_type, owner_msgdef


def _get_message_definition(
    type_: "Type",
    all_definitions: dict[str, "MessageDefinition"],
) -> "MessageDefinition":
    """Get the message definition for a type.

    Tries multiple key formats to find the definition:
    - package_name/msg/type_name (e.g., "geometry_msgs/msg/Point")
    - package_name/type_name (e.g., "geometry_msgs/Point")
    - type_name (e.g., "Point")
    """
    if type_.is_primitive:
        raise ValidationError(f"Cannot get message definition for primitive type '{type_}'")

    # Try with package name first
    if type_.package_name:
        # Try full path with /msg/
        type_path = f"{type_.package_name}/msg/{type_.type_name}"
        if type_path in all_definitions:
            return all_definitions[type_path]

        # Try without /msg/
        type_path = f"{type_.package_name}/{type_.type_name}"
        if type_path in all_definitions:
            return all_definitions[type_path]

    # Try just the type name
    if type_.type_name in all_definitions:
        return all_definitions[type_.type_name]

    raise ValidationError(f"Message definition not found for type '{type_}'")


def _extract_package_name(full_name: str | None) -> str | None:
    """Extract package name from full message name like 'geometry_msgs/msg/Point'."""
    if not full_name:
        return None
    parts = full_name.split("/")
    if len(parts) >= 2:
        return parts[0]
    return None


# Importing modifiers registers every ``.@op`` implementation into ``_MODIFIERS``.
# Done at the bottom to break the models <-> modifiers import cycle.
from ros_parser.message_path import modifiers as _modifiers  # noqa: E402, F401
