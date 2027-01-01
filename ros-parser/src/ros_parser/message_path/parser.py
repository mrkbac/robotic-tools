"""Parser for FoxQL, Foxglove's message path syntax, and our additions to it."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NoReturn, TypeAlias, TypeVar

from .expression import (
    ArrayLiteral,
    Binary,
    Call,
    CurrentValue,
    ExpressionFilter,
    ExpressionStep,
    Literal,
    PathRef,
    Steps,
    TruthTest,
    Unary,
    VariableRef,
)
from .models import (
    _MODIFIERS,
    _STREAM_REDUCERS,
    _STREAM_TRANSFORMS,
    ArrayIndex,
    ArraySlice,
    Comparison,
    ComparisonOperator,
    CompoundFilter,
    CurrentValueComparison,
    CurrentValueInExpression,
    Expression,
    FieldAccess,
    Filter,
    FilterExpression,
    FilterFieldRef,
    FilterValue,
    InExpression,
    MathModifier,
    MessagePath,
    MessagePathError,
    MessagePathSyntaxError,
    ModifierArgument,
    ModifierFieldRef,
    PathSegment,
    StreamModifier,
    Variable,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T")

_COMPARISONS = ("==", "!=", ">=", "<=", ">", "<")
_KEYWORDS = {"true", "false", "null", "and", "or", "not"}

# Functions of several values, without a first one that the others change
_PREFIX_FUNCTIONS = {"array", "atan2", "hypot", "concat"}

# Functions whose arguments are values. In others, a bare name is a field of the input.
_VALUE_FUNCTIONS = _PREFIX_FUNCTIONS | {
    *("add", "sub", "mul", "div", "gradient", "contains", "starts_with", "ends_with")
}

_DIGITS = r"[0-9](?:_?[0-9])*"
_DECIMAL = r"(?:0|[1-9](?:_?[0-9])*)"
_INTEGER_RE = re.compile(
    r"0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|0[oO][0-7](?:_?[0-7])*"
)
_NUMBER_RE = re.compile(
    rf"(?:{_DECIMAL}?\.{_DIGITS}|{_DECIMAL})(?:[eE][+-]?{_DIGITS})?(?![A-Za-z0-9_.])"
)
_OLD_INTEGER_RE = re.compile(r"0[0-9]+(?![A-Za-z0-9_.])")
_SPACES_RE = re.compile(r"\s*")
_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_-])")
_CALL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?=\()")
_TOPIC_RE = re.compile(r"/?[A-Za-z0-9_][A-Za-z0-9_/-]*|/-[A-Za-z0-9_/-]*")
_BACKTICK_RE = re.compile(r"`((?:[^`]|``)+)`")
_QUOTED_NAME_RE = re.compile(r'"((?:[^"\\]|\\["\\])+)"')
_QUOTED_FUNCTION_RE = re.compile(r'"(?:[^"\\]|\\.)*"\.[A-Za-z0-9_-]+\(')
_STRING_RE = re.compile(r"'((?:[^'\\]|\\.)*)'" + r'|"((?:[^"\\]|\\.)*)"', re.DOTALL)
_VARIABLE_RE = re.compile(r"\$([A-Za-z0-9_][A-Za-z0-9_-]*)")
_SLICE_INDEX_RE = re.compile(r"[+-]?[0-9]+")
_FILTER_END_RE = re.compile(r"\s*(?:[)}]|&&|\|\||(?:and|or)(?![A-Za-z0-9_-]))", re.IGNORECASE)
_FILTER_FUNCTION_RE = re.compile(r"\.(?:@|[A-Za-z_][A-Za-z0-9_]*\()")
_ESCAPE_RE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))", re.DOTALL)
_ESCAPES = {
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "\\": "\\",
    "/": "/",
    "'": "'",
    '"': '"',
}


@dataclass
class _ExpressionCall:
    """A call like ``.sub(/a.x)``, whose arguments read the message and not its input."""

    name: str
    args: list[Expression]


_Step: TypeAlias = PathSegment | _ExpressionCall


def _create_legacy_modifier(name: str, arguments: list[ModifierArgument]) -> PathSegment:
    if name in _MODIFIERS:
        return MathModifier(operation=name, arguments=arguments)
    if name in _STREAM_TRANSFORMS and not arguments:
        return StreamModifier(operation=name)
    raise _create_unknown_error(name)


def _create_unknown_error(name: str) -> MessagePathError:
    hint = (
        f"; over all messages it is '.@@{name}'"
        if name in _STREAM_REDUCERS | _STREAM_TRANSFORMS
        else ""
    )
    return MessagePathError(f"Unknown math modifier '{name}'{hint}")


def _create_call(name: str, args: list[ModifierArgument | Expression]) -> _Step:
    """``.name(args)``, as a segment if no argument reads the message."""
    if name not in _MODIFIERS and (name not in _STREAM_TRANSFORMS or args):
        raise _create_unknown_error(name)
    if name not in _MODIFIERS:
        return StreamModifier(operation=name)
    constants: list[ModifierArgument] = [arg for arg in args if not isinstance(arg, Expression)]
    if len(constants) == len(args):
        return MathModifier(operation=name, arguments=constants, is_call=True)
    return _ExpressionCall(
        name,
        [arg if isinstance(arg, Expression) else _argument_to_expression(arg) for arg in args],
    )


def _argument_to_expression(arg: ModifierArgument) -> Expression:
    if isinstance(arg, Variable):
        return VariableRef(arg.name)
    if isinstance(arg, ModifierFieldRef):
        raise MessagePathError(
            f"Field '{arg.field_path}' cannot be combined with an argument that has a topic"
        )
    return Literal(arg)


def _expression_to_argument(expression: Expression) -> ModifierArgument | Expression:
    """The constant that ``expression`` is, or itself."""
    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, VariableRef):
        return Variable(expression.name)
    if isinstance(expression, Unary) and expression.op == "-":
        value = _expression_to_argument(expression.operand)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value
    return expression


def _with_steps(value: Expression, steps: list[_Step]) -> Expression:
    """``value`` with ``steps`` after it."""
    for step in steps:
        if isinstance(step, _ExpressionCall):
            value = Call(step.name, [value, *step.args])
        elif isinstance(value, (PathRef, Steps)):
            value = replace(value, segments=[*value.segments, step])
        else:
            value = Steps(value, [step])
    return value


def _create_message_path(expression: Expression) -> MessagePath:
    topics = {path.topic for path in expression.paths()}
    if len(topics) > 1:
        raise MessagePathError(
            f"An expression can only use one topic, not {', '.join(sorted(topics))}"
        )
    topic = next(iter(topics), "")
    root, segments = _split_stream(expression)
    if isinstance(root, PathRef):
        return MessagePath(topic, [*root.segments, *segments])
    return MessagePath(topic, segments, root)


def _split_stream(expression: Expression) -> tuple[Expression, list[PathSegment]]:
    """What to evaluate per message, and the segments from the first over several messages on."""
    if isinstance(expression, PathRef):
        return expression, []
    if isinstance(expression, Steps):
        root, segments = _split_stream(expression.expression)
        return root, [*segments, *expression.segments]
    streams = [child for child in expression.children() if child.has_stream()]
    if not streams:
        return expression, []
    if len(streams) > 1 or any(
        True for child in expression.children() if child is not streams[0] for _ in child.paths()
    ):
        raise MessagePathError(
            "A function over several messages can only be combined with constants, "
            "not with other fields"
        )
    root, segments = _split_stream(streams[0])
    return root, [*segments, ExpressionStep(expression.replace_child(streams[0], CurrentValue()))]


class _Parser:
    """Recursive descent with one method per rule."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._furthest = 0
        self._is_in_filter = False  # where paths start at the element, without a topic

    def parse(self) -> MessagePath:
        text = self._text.strip()
        is_constant = text.lower() in _KEYWORDS or any(
            regex.fullmatch(text) for regex in (_INTEGER_RE, _NUMBER_RE)
        )
        # Alone, a path may have a topic that is something else in an expression: `2d/scan.x`
        rules = (self._expression,) if is_constant else (self._path, self._expression)
        for rule in rules:
            self._pos = 0
            try:
                self._spaces()
                expression = rule()
                self._spaces()
                if self._pos < len(self._text):
                    self._fail()
                return _create_message_path(expression)
            except MessagePathSyntaxError:
                continue
            except RecursionError:
                break
        raise MessagePathSyntaxError(
            f"Cannot read message path at position {self._furthest + 1}: {self._text!r}"
        )

    # Reading text

    def _fail(self) -> NoReturn:
        """Record how far the text makes sense, and give up the rule."""
        self._furthest = max(self._furthest, self._pos)
        raise MessagePathSyntaxError

    def _match(self, regex: re.Pattern[str]) -> re.Match[str] | None:
        match = regex.match(self._text, self._pos)
        if match is not None:
            self._pos = match.end()
        return match

    def _require_match(self, regex: re.Pattern[str]) -> re.Match[str]:
        match = self._match(regex)
        if match is None:
            self._fail()
        return match

    def _spaces(self) -> bool:
        """Skip spaces, and tell whether there were any."""
        return bool(self._require_match(_SPACES_RE)[0])

    def _peek(self, length: int = 1) -> str:
        return self._text[self._pos : self._pos + length]

    def _accept(self, *options: str) -> str | None:
        """Read the first of ``options`` that is here."""
        for option in options:
            if self._text.startswith(option, self._pos):
                self._pos += len(option)
                return option
        self._furthest = max(self._furthest, self._pos)
        return None

    def _require(self, option: str) -> None:
        if self._accept(option) is None:
            self._fail()

    def _keyword(self, word: str) -> bool:
        """Read ``word`` in any case, if it is a whole word."""
        match = _WORD_RE.match(self._text, self._pos)
        if match is None or match[0].lower() != word:
            return False
        self._pos = match.end()
        return True

    def _spaced_operator(self, *operators: str) -> str | None:
        """Read an operator with spaces around it, as ``-`` and ``/`` are also part of names."""
        start = self._pos
        if self._spaces():
            for operator in operators:
                found = (
                    self._keyword(operator)
                    if operator in _KEYWORDS
                    else self._accept(operator) is not None
                )
                if found and self._spaces():
                    return operator
                if found:
                    self._furthest = max(self._furthest, self._pos)
                    break
        self._pos = start
        return None

    def _items(self, close: str, item: Callable[[], _T]) -> list[_T]:
        """Items with commas in between, and maybe one at the end."""
        items: list[_T] = []
        self._spaces()
        while self._accept(close) is None:
            items.append(item())
            self._spaces()
            if self._accept(",") is None:
                self._require(close)
                break
            self._spaces()
        return items

    # Names and values

    def _name(self) -> str:
        backticks = self._match(_BACKTICK_RE)
        if backticks is not None:
            return backticks[1].replace("``", "`")
        quoted = self._match(_QUOTED_NAME_RE)
        if quoted is not None:
            return re.sub(r"\\(.)", r"\1", quoted[1])
        return self._require_match(_NAME_RE)[0]

    def _variable(self) -> Variable:
        return Variable(self._require_match(_VARIABLE_RE)[1])

    def _number(self) -> int | float:
        integer = self._match(_INTEGER_RE)
        if integer is not None:
            return int(integer[0], 0)
        text = self._require_match(_NUMBER_RE)[0].replace("_", "")
        return int(text) if text.isdigit() else float(text)

    def _string(self, *, is_strict: bool) -> str:
        """A text in quotes. Outside of filters, only the escapes of JSON are valid."""
        start = self._pos
        match = self._require_match(_STRING_RE)
        text = match[1] if match[1] is not None else match[2]

        def unescape(escape: re.Match[str]) -> str:
            if escape[1] is not None:
                return chr(int(escape[1], 16))
            if is_strict and escape[2] not in _ESCAPES:
                self._pos = start + 1 + escape.start()
                self._fail()
            return _ESCAPES.get(escape[2], escape[0])

        return _ESCAPE_RE.sub(unescape, text)

    # Paths

    def _path(self) -> Expression:
        if self._is_in_filter:
            return self._element_path()
        if self._peek() in {"`", '"'}:
            if _QUOTED_FUNCTION_RE.match(self._text, self._pos):
                self._fail()
            topic = self._name()
        else:
            topic = self._require_match(_TOPIC_RE)[0]
        if self._peek() == "(":
            self._fail()
        return _with_steps(PathRef(topic, []), self._steps())

    def _element_path(self) -> Expression:
        """A path in a filter, like ``pose.x.abs()``, or ``.norm()`` of the element itself."""
        if _FILTER_FUNCTION_RE.match(self._text, self._pos):
            return _with_steps(PathRef("", []), self._steps())
        return _with_steps(PathRef("", [FieldAccess(self._name())]), self._steps())

    def _steps(self) -> list[_Step]:
        """The fields, slices, filters and functions after a value."""
        steps: list[_Step] = []
        while True:
            start = self._pos
            self._spaces()
            if self._accept("[") is not None:
                steps.append(self._slice())
            elif self._accept("{") is not None:
                steps.append(self._filter())
            elif self._accept(".@@") is not None:
                steps.append(self._stream_modifier())
            elif self._accept(".@") is not None:
                steps.append(self._legacy_modifier())
            elif self._accept(".") is not None:
                steps.append(self._field_or_call())
            else:
                self._pos = start
                return steps

    def _field_or_call(self) -> _Step:
        name = self._match(_CALL_RE)
        return FieldAccess(self._name()) if name is None else self._call(name[0])

    def _call(self, name: str) -> _Step:
        self._require("(")
        return _create_call(name, self._items(")", lambda: self._argument(name)))

    def _argument(self, name: str) -> ModifierArgument | Expression:
        start = self._pos
        if name not in _VALUE_FUNCTIONS and self._match(_WORD_RE) is not None:
            self._pos = start
            return ModifierFieldRef(self._field_path())
        return _expression_to_argument(self._expression())

    def _legacy_modifier(self) -> PathSegment:
        name = self._require_match(_NAME_RE)[0]
        arguments: list[ModifierArgument] = []
        if self._accept("(") is not None:
            arguments = self._items(")", self._legacy_argument)
        return _create_legacy_modifier(name, arguments)

    def _legacy_argument(self) -> ModifierArgument:
        value = self._filter_value()
        return ModifierFieldRef(value.field_path) if isinstance(value, FilterFieldRef) else value

    def _stream_modifier(self) -> StreamModifier:
        name = self._require_match(_NAME_RE)[0]
        if name not in _STREAM_TRANSFORMS and name not in _STREAM_REDUCERS:
            raise MessagePathError(f"Unknown stream modifier '{name}'")
        return StreamModifier(operation=name)

    def _slice(self) -> PathSegment:
        self._spaces()
        start = self._slice_index()
        self._spaces()
        if self._accept("]") is not None and start is not None:
            return ArrayIndex(index=start)
        self._require(":")
        self._spaces()
        end = self._slice_index()
        self._spaces()
        self._require("]")
        return ArraySlice(start=start, end=end)

    def _slice_index(self) -> int | Variable | None:
        if self._peek() == "$":
            return self._variable()
        index = self._match(_SLICE_INDEX_RE)
        return None if index is None else int(index[0])

    # Filters

    def _filter(self) -> Filter:
        self._spaces()
        expression = self._filter_or()
        self._spaces()
        self._require("}")
        return Filter(expression=expression)

    def _filter_or(self) -> FilterExpression:
        children = [self._filter_and()]
        while self._filter_operator("||", "or"):
            children.append(self._filter_and())
        return children[0] if len(children) == 1 else CompoundFilter(op="or", children=children)

    def _filter_and(self) -> FilterExpression:
        children = [self._filter_not()]
        while self._filter_operator("&&", "and"):
            children.append(self._filter_not())
        return children[0] if len(children) == 1 else CompoundFilter(op="and", children=children)

    def _filter_operator(self, symbol: str, word: str) -> bool:
        self._spaces()
        is_found = self._accept(symbol) is not None or self._keyword(word)
        self._spaces()
        return is_found

    def _filter_not(self) -> FilterExpression:
        if (self._peek(2) != "!=" and self._accept("!") is not None) or self._is_filter_not():
            self._spaces()
            return CompoundFilter(op="not", children=[self._filter_not()])
        start = self._pos
        if self._accept("(") is not None:
            try:
                self._spaces()
                expression = self._filter_or()
                self._spaces()
                self._require(")")
                self._require_filter_end()
            except MessagePathSyntaxError:  # As in `(x - y).abs() < 1`
                self._pos = start
            else:
                return expression
            return self._expression_filter()
        is_number = _NUMBER_RE.match(self._text, self._pos) is not None
        try:
            comparison = self._comparison()
            self._require_filter_end()
            if is_number and isinstance(comparison, Comparison) and comparison.has_field_value:
                self._fail()  # As in `4 <= x`, while `4 <= 5` has a field with the name 4
        except MessagePathSyntaxError:
            self._pos = start
            return self._expression_filter()
        return comparison

    def _require_filter_end(self) -> None:
        if _FILTER_END_RE.match(self._text, self._pos) is None:
            self._fail()

    def _expression_filter(self) -> ExpressionFilter:
        """A condition with math or functions, or a field or function alone as a truth test."""
        was_in_filter, self._is_in_filter = self._is_in_filter, True
        try:
            expression = self._logical_not()
        finally:
            self._is_in_filter = was_in_filter
        if not (expression.is_condition or isinstance(expression, (PathRef, Steps, Call))):
            self._fail()
        if expression.has_stream():
            raise MessagePathError("A filter cannot use a function over several messages")
        return ExpressionFilter(expression)

    def _is_filter_not(self) -> bool:
        """Read ``not``, unless it is a field as in ``not == 1``."""
        start = self._pos
        if self._keyword("not") and self._spaces() and self._peek() not in {"=", "!", "<", ">"}:
            return True
        self._pos = start
        return False

    def _comparison(self) -> FilterExpression:
        if self._is_in_list():
            return CurrentValueInExpression(values=self._items("]", self._current_filter_value))
        operator = self._accept(*_COMPARISONS)
        if operator is not None:
            self._spaces()
            return CurrentValueComparison(
                operator=ComparisonOperator(operator), value=self._current_filter_value()
            )
        field_path = self._field_path()
        self._spaces()
        if self._is_in_list():
            return InExpression(field_path=field_path, values=self._items("]", self._filter_value))
        operator = self._accept(*_COMPARISONS)
        if operator is None:
            self._fail()
        self._spaces()
        return Comparison(
            field_path=field_path,
            operator=ComparisonOperator(operator),
            value=self._filter_value(),
        )

    def _is_in_list(self) -> bool:
        return self._match(_IN_LIST_RE) is not None

    def _field_path(self) -> str:
        """A path like ``a.b``; names with other characters are in backticks."""
        names = [self._name()]
        while self._accept(".") is not None:
            names.append(self._name())
        return ".".join(
            name if _NAME_RE.fullmatch(name) else "`" + name.replace("`", "``") + "`"
            for name in names
        )

    def _filter_value(self) -> FilterValue:
        is_field = self._peek() == "`" or (
            _WORD_RE.match(self._text, self._pos) and not self._is_constant_word()
        )
        return FilterFieldRef(self._field_path()) if is_field else self._current_filter_value()

    def _is_constant_word(self) -> bool:
        return _CONSTANT_RE.match(self._text, self._pos) is not None

    def _current_filter_value(self) -> bool | int | float | str | Variable | None:
        next_char = self._peek()
        if next_char == "$":
            return self._variable()
        if next_char in {"'", '"'}:
            return self._string(is_strict=False)
        constant = self._match(_CONSTANT_RE)
        if constant is not None:
            word = constant[0].lower()
            return None if word == "null" else word == "true"
        return self._signed_number()

    def _signed_number(self) -> int | float:
        sign = -1 if self._accept("-", "+") == "-" else 1
        old = self._match(_OLD_INTEGER_RE)  # `007`, which only older filters have
        return sign * (self._number() if old is None else int(old[0]))

    # Expressions

    def _expression(self) -> Expression:
        return self._logic("or", lambda: self._logic("and", self._logical_not))

    def _logic(self, operator: str, operand: Callable[[], Expression]) -> Expression:
        left = operand()
        while self._spaced_operator(operator) is not None:
            left = Binary(operator, self._truth_test(left), self._truth_test(operand()))
        return left

    def _truth_test(self, operand: Expression) -> Expression:
        return TruthTest(operand) if self._is_in_filter and not operand.is_condition else operand

    def _binary(self, operators: tuple[str, ...], operand: Callable[[], Expression]) -> Expression:
        left = operand()
        while (operator := self._spaced_operator(*operators)) is not None:
            left = Binary(operator, left, operand())
        return left

    def _logical_not(self) -> Expression:
        """``not`` binds looser than comparisons: ``not /a.x == 1`` is ``not (/a.x == 1)``."""
        start = self._pos
        if self._keyword("not") and self._spaces():
            return Unary("not", self._truth_test(self._logical_not()))
        self._pos = start
        left = self._additive()
        if self._is_in_filter:
            operator = self._filter_comparison()
        else:
            operator = self._spaced_operator(*_COMPARISONS)
        return left if operator is None else Binary(operator, left, self._additive())

    def _filter_comparison(self) -> str | None:
        """In filters, comparisons need no spaces around them."""
        start = self._pos
        self._spaces()
        operator = self._accept(*_COMPARISONS)
        if operator is None:
            self._pos = start
        else:
            self._spaces()
        return operator

    def _additive(self) -> Expression:
        return self._binary(("+", "-"), lambda: self._binary(("*", "/", "%"), self._unary))

    def _unary(self) -> Expression:
        """``-2 ** x`` is ``-(2 ** x)``; the exponent may be negative: ``2 ** -1``."""
        sign = self._accept("-", "+")
        if sign is not None:
            self._spaces()
            return Unary(sign, self._unary())
        base = self._primary()
        return base if self._spaced_operator("**") is None else Binary("**", base, self._unary())

    def _primary(self) -> Expression:
        next_char = self._peek()
        if next_char == "(":
            return _with_steps(self._group(), self._steps())
        if next_char == "$":
            return _with_steps(VariableRef(self._variable().name), self._steps())
        if next_char == "'" or (next_char == '"' and not self._is_quoted_topic()):
            return _with_steps(Literal(self._string(is_strict=True)), self._steps())
        if self._accept("[") is not None:
            return _with_steps(ArrayLiteral(self._items("]", self._expression)), self._steps())
        if self._is_in_filter and _FILTER_FUNCTION_RE.match(self._text, self._pos):
            return self._path()
        if next_char.isdigit() or next_char == ".":
            return Literal(self._number())
        constant = self._match(_CONSTANT_RE)
        if constant is not None:
            word = constant[0].lower()
            return Literal(None if word == "null" else word == "true")
        name = self._match(_CALL_RE)
        if name is not None:
            return _with_steps(self._prefix_call(name[0]), self._steps())
        if _WORD_RE.match(self._text, self._pos) and any(map(self._keyword, _KEYWORDS)):
            self._fail()
        return self._path()

    def _is_quoted_topic(self) -> bool:
        """``"/my topic".x``: a topic in quotes needs a field, else it is a text.

        In a filter it is a field, which can also have a function: ``{"my field".abs() > 1}``.
        """
        return (
            self._is_in_filter or _QUOTED_FUNCTION_RE.match(self._text, self._pos) is None
        ) and (_QUOTED_TOPIC_RE.match(self._text, self._pos) is not None)

    def _group(self) -> Expression:
        self._require("(")
        self._spaces()
        expression = self._expression()
        self._spaces()
        self._require(")")
        return expression

    def _prefix_call(self, name: str) -> Expression:
        """``atan2(y, x)``, or ``abs(x)``, which is ``(x).abs()``."""
        self._require("(")
        args = self._items(")", self._expression)
        if name in _PREFIX_FUNCTIONS:
            return Call(name, args)
        if not args:
            self._fail()
        call = _create_call(name, [_expression_to_argument(arg) for arg in args[1:]])
        return _with_steps(args[0], [call])


_IN_LIST_RE = re.compile(r"in\s*\[(?!\s*\])")
_CONSTANT_RE = re.compile(r"(?:true|false|null)(?![A-Za-z0-9_/.`-])", re.IGNORECASE)
_QUOTED_TOPIC_RE = re.compile(r'"(?:[^"\\]|\\["\\])+"\s*[.{\[]')


def parse_message_path(path: str) -> MessagePath:
    """
    Parse a message path or FoxQL expression.

    Args:
        path: The source, e.g. ``/topic.field[0]{x>5}`` or ``/topic.a.abs() - /topic.b``

    Returns:
        Parsed MessagePath object

    Raises:
        MessagePathSyntaxError: If the syntax is invalid; also a ``LarkError``
        MessagePathError: If a function is unknown, or the expression cannot be evaluated
    """
    return _Parser(path).parse()
