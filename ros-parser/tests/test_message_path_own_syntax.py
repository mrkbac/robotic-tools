"""What message paths have in addition to FoxQL, with the same results as in Digitalis."""

from __future__ import annotations

import array
import math
from typing import Any

import pytest
from ros_parser import parse_schema_to_definitions
from ros_parser.message_path import (
    MessagePath,
    MessagePathError,
    MessagePathSyntaxError,
    ValidationError,
    parse_message_path,
)

MESSAGE = {
    "objects": [
        {"name": "car", "score": 1, "on": True, "error": 1, "sizes": [1, 2], "p": {"x": 3, "y": 4}},
        {"name": "bus", "score": 3, "on": False, "error": 0, "sizes": [3], "p": {"x": 0, "y": 1}},
        {"name": "van", "score": 3, "sizes": [], "p": {"x": 6, "y": 8}},
    ],
    "numbers": [1, 5, -5],
    "floats": memoryview(array.array("d", [2, 4])),
    "ids": [9007199254740993, 9007199254740995],
    "none": [],
    "matrix": [[1, 2], [3, 4]],
    "odd": [{"p": {"x": None, "y": 1}}, {"p": {"x": 3, "y": 4}}, {"p": {"x": 6, "y": 8}}],
    "mixed": [1, "abc", [1, 2], None],
    "nans": [{"v": math.nan}, {"v": 1.0}, {"v": 0.0}],
}


def _values(path: str) -> list[Any]:
    """The values of a path: those of a list, a single one, or none."""
    result = parse_message_path(path).apply(MESSAGE)
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        # No value of these has a length of its own
        ("/t.objects[:].length()", [3]),
        ("/t.objects[:]{score>1}.length()", [2]),
        ("/t.objects[:]{score>9}.length()", [0]),
        ("/t.objects[:]{score>9}{score>10}.length()", [0]),
        ("/t.objects[:]{score>9}.score.length()", [0]),
        ("/t.objects[:]{score>9}.score.max()", []),
        ("/t.objects[:]{score>1}.score.length()", [2]),
        ("/t.objects[1:2].length()", [2]),
        ("/t.numbers[:]{.abs()>2}.length()", [2]),
        # Only the present ones count
        ("/t.objects[:].error.length()", [2]),
        ("/t.objects[:].score.max()", [3]),
        ("/t.objects[:].error.mean()", [0.5]),
        ("/t.numbers[:].abs().max()", [5]),
        ("/t.numbers[:].max().mul(2)", [10]),
        ("/t.floats[:].sum()", [6]),
        ("/t.numbers[0:1].norm()", [math.sqrt(26)]),
        ("/t.numbers[:].contains(5)", [True]),
        # In math, and as an argument
        ("/t.objects[:].score.max() * 2", [6]),
        ("/t.objects[:].score - /t.objects[:].score.min()", [0, 2, 2]),
        ("/t.objects[:].score.max() == 3", [True]),
        ("(/t.objects[:].score * 2).max()", [6]),
        ("max(/t.objects[:].score)", [3]),
        ("(/t.objects[:]{score>1}).length()", [2]),
        ("hypot(/t.numbers[:].max(), 12)", [13]),
        ("/t.objects[:]{sizes[:].length()==1}.name", ["bus"]),
        # Could be empty texts as well
        ("/t.none[:].length()", []),
        ("/t.none[:].string().length()", []),
        # A value without a result at the start does not change what the function takes
        ("/t.odd[:].p.norm()", [5, 10]),
        ("/t.odd[:].p.norm() * 2", [10, 20]),
        ("/t.mixed[:].length()", [3, 2]),
        ("/t.mixed[:].max()", [2]),
        # One after the other
        ("/t.objects[:].p.norm().max()", [10]),
        ("/t.objects[:].name.length().max()", [3]),
        ("/t.objects[:].sizes.max().max()", [3]),
        ("/t.objects[:]{score>1}.sizes.length().sum().mul(2)", [2]),
        ("/t.objects[:]{score>9}.name.length().length()", [0]),
        # Each value has one of its own, as in FoxQL
        ("/t.objects[:].name.length()", [3, 3, 3]),
        ("/t.objects[:]{score>9}.name.length()", []),
        ("/t.objects[:]{score>9}.sizes[:].length()", [0]),
        ("/t.objects[:]{score>9}.name.lower().length()", []),
        ("/t.objects[:].sizes.length()", [2, 1, 0]),
        ("/t.objects[:].sizes.max()", [2, 3]),
        ("array(/t.objects[:].name).length()", [3]),
        # None of them has a norm
        ("/t.objects[:].name.norm()", []),
    ],
)
def test_list_function_takes_each_or_all(path: str, expected: list[Any]) -> None:
    assert _values(path) == expected


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ("{score==score.max()}", ["bus", "van"]),
        ("{score==max(score)}", ["bus", "van"]),
        ("{(score - score.max()).abs() < 1}", ["bus", "van"]),
        ("{score - score.@max>=0}", ["bus", "van"]),
        ("{score<score.mean()}", ["car"]),
        ("{error==error.max()}", ["car"]),
        ("{p.y>=(p.x + p.y).max() - 6}", ["van"]),
        ("{score==score.max() and not error==0}", []),
        ("{score.max()==3}", ["car", "bus", "van"]),
        ("{nope.max()==null and on}", ["car"]),
        ("{score.max()}", ["car", "bus", "van"]),
        ("{(score).max()}", ["car", "bus", "van"]),
        ("{error.min()}", []),
        ("{not error.min()}", ["car", "bus", "van"]),
        ("{nope.sum()==0}", []),
        ("{nope.sum()==null}", ["car", "bus", "van"]),
        # Each object has sizes of its own
        ("{sizes.max()==3}", ["bus"]),
        ("{sizes.max() - 1==1}", ["car"]),
        # Their largest sum is that of all
        ("{sizes.sum()==sizes.sum().max()}", ["car", "bus"]),
        ("{sizes[:].sum()==sizes[:].sum().max()}", ["car", "bus"]),
        # Of all, not only of what the filter before leaves
        ("{score<2}{score==score.max()}", []),
    ],
)
def test_filter_compares_with_whole_list(filters: str, expected: list[str]) -> None:
    assert _values(f"/t.objects[:]{filters}.name") == expected


def test_filter_compares_with_whole_list_for_other_selections() -> None:
    assert _values("/t.objects[0]{score<score.max()}.name") == ["car"]
    assert _values("/t.objects[0]{score==score.max()}.name") == []
    assert _values("/t.objects[0:1]{score==score.min()}.name") == ["car"]
    assert _values("/t.objects{score==score.max()}{score==score.max()}.name") == ["bus", "van"]
    assert _values("/t.objects{score<2}{score==score.max()}.name") == []
    assert _values("/t.objects[:]{score==score.max()}.score * 2") == [6, 6]
    assert _values("/t.matrix[0]{.abs()==.max()}") == [2]
    assert _values("/t.objects[:].sizes[0]{.abs()>9}.length()") == [0]
    assert _values("/t.objects[:].sizes[0]{.abs()>.max()}") == []
    assert _values("/t.objects[:].sizes[0]{.abs()>.max()}.length()") == [0]
    assert _values("/t.objects[:].sizes[:]{.abs()>.max()}.length()") == [0]
    # Each list has a largest size of its own
    assert _values("/t.objects[:].sizes[:]{.abs()==.max()}") == [2, 3]
    assert _values("/t.objects[:].sizes[0]{.abs()<.max()}") == [1]
    assert _values("/t.ids[:]{.max() - 9007199254740993 == 2}") == MESSAGE["ids"]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ("{on}", ["car"]),
        ("{(on)}", ["car"]),
        ("{error}", ["car"]),
        ("{nope}", []),
        ("{name}", ["car", "bus", "van"]),
        ("{p}", ["car", "bus", "van"]),
        ("{sizes.max()}", ["car", "bus"]),
        ('{name.contains("a")}', ["car", "van"]),
        ('{contains(name, "a")}', ["car", "van"]),
        ('{not name.contains("a")}', ["bus"]),
        ("{not on}", ["bus"]),
        ("{not error==1}", ["bus"]),
        ("{not error + 0==1}", ["bus"]),
        ("{not not error==1}", ["car"]),
        ("{not error==null}", ["car", "bus"]),
        ("{(name and on) == true}", ["car"]),
        ("{(score.max() and on) == true}", ["car"]),
        ("{(name.lower() or on) == true}", ["car", "bus", "van"]),
        ("{(not name.lower()) == false}", ["car", "bus", "van"]),
        ("{error==null or not error==1}", ["bus", "van"]),
        ("{not (error==1 and score==1)}", ["bus", "van"]),
        ("{not (error==1 or score==1)}", ["bus"]),
        ('{not score=="1"}', []),
        ("{sizes + 1 > 0}", []),
    ],
)
def test_filter_with_field_alone_or_missing(filters: str, expected: list[str]) -> None:
    assert _values(f"/t.objects[:]{filters}.name") == expected


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ("{p.norm() < 6}", ["car", "bus"]),
        ("{p.@norm<6}", ["car", "bus"]),
        ("{.length() > 0}", []),
        ("{(p.x - p.y).abs() == 1 && score > 1}", ["bus"]),
        ("{((p.x - p.y).abs() == 1 && score > 1) || on}", ["car", "bus"]),
        ("{(score > 1) == (p.x > 5)}", ["car", "van"]),
        ("{p.x == p.y - 1}", ["car", "bus"]),
        ("{4 <= p.y}", ["car", "van"]),
        ('{"p".x}', ["car", "van"]),
        ('{"p".x.abs() == 3}', ["car"]),
        ('{"name".length() == 3 and "p".norm() < 2}', ["bus"]),
        ('{"car" == name.lower()}', ["car"]),
        ("{`p`.x.add(score) >= 4 and !on}", []),
        ("{score.add($one) == 2}", ["car"]),
        ("{score == $one.add(0)}", ["car"]),
    ],
)
def test_filter_with_functions_and_math(filters: str, expected: list[str]) -> None:
    path = parse_message_path(f"/t.objects[:]{filters}.name")
    assert path.apply(MESSAGE, {"one": 1}) == expected


@pytest.mark.parametrize("filters", ["{1 == 5}", "{1 in [5]}", "{1 == 005}", "{1 == 5 && 1 < 6}"])
def test_filter_reads_field_with_numeric_name(filters: str) -> None:
    path = parse_message_path(f"/t.items[:]{filters}.1")
    assert path.apply({"items": [{"1": 5}, {"1": 7}]}) == [5]


def test_filter_treats_nan_as_false() -> None:
    assert _values("/t.nans[:]{v}.v") == [1.0]
    assert len(_values("/t.nans[:]{not v}.v")) == 2


@pytest.mark.parametrize(
    "filters",
    [
        "{x - 1}",
        "{-x}",
        "{true}",
        "{1}",
        "{$v}",
        "{x y}",
        "{(x}",
        "{/a.x > 1}",
        "{(x) 1}",
    ],
)
def test_filter_that_is_no_condition(filters: str) -> None:
    with pytest.raises(MessagePathSyntaxError):
        parse_message_path(f"/t.a[:]{filters}")


def test_filter_refuses_function_over_messages() -> None:
    with pytest.raises(MessagePathError, match="several messages"):
        parse_message_path("/t.a[:]{x.delta() > 1}")


def test_filter_reads_many_parentheses_quickly() -> None:
    nested = "(" * 40 + "score - 1" + ")" * 40
    assert _values(f"/t.objects[:]{{{nested} > 1}}.name") == ["bus", "van"]


SCHEMA = b"""test_msgs/Item[] items
string[] texts
int32[] numbers
================================================================================
MSG: test_msgs/Item
float64 score
string name
bool on
float64[] sizes
"""


def _resolve(source: str) -> tuple[MessagePath, str]:
    definitions = parse_schema_to_definitions("test_msgs/msg/Sample", SCHEMA)
    root = definitions.get("test_msgs/msg/Sample") or definitions["test_msgs/Sample"]
    path = parse_message_path(source)
    return path, str(path.resolve_type(root, definitions)[0])


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/t.items[:].length()", "int64"),
        ("/t.items[:].score.max()", "float64"),
        ("/t.numbers[:].max()", "int32"),
        ("/t.items[:].name.length()", "int64[]"),
        ("/t.items[:].name.length().max()", "int64"),
        ("/t.items[:].sizes.max()", "float64[]"),
        ("/t.items[:].score.max() + 1", "float64"),
        ("/t.items[:]{score==score.max()}.name", "string[]"),
        ("/t.items[:]{sizes.max() > score.max().abs()}.name", "string[]"),
        ("/t.items[:]{(score * 2).max() > $limit}.name", "string[]"),
        ("/t.items[:]{on}.score", "float64[]"),
        ("/t.items[:]{nope.max()==null}.score", "float64[]"),
        ("/t.items[:]{on and not name.contains('a')}.score", "float64[]"),
        ("/t.numbers[:]{.abs() > 2}", "int32[]"),
    ],
)
def test_resolve_type(source: str, expected: str) -> None:
    assert _resolve(source)[1] == expected


@pytest.mark.parametrize(
    "source",
    [
        "/t.items[:].name.max()",
        "/t.numbers[:].contains(/t.numbers[0])",
        "/t.items[:]{nope}.name",
        "/t.items[:]{nope.max()==1}.name",
        "/t.items[:]{name==name.max()}.name",
        "/t.items[:]{score.lower()=='a'}.name",
        "/t.items[:]{score.abs()=='a'}.name",
    ],
)
def test_resolve_type_invalid(source: str) -> None:
    with pytest.raises(ValidationError):
        _resolve(source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/t.items[:].length()", 0),
        ("/t.items[:].score.sum()", 0),
        ("/t.items[:].score.max()", None),
        ("/t.texts[:].length()", []),
        ("/t.texts[:].lower().length()", []),
        ("/t.texts[:].length().length()", 0),
        ("/t.items[:]{(name and on) == true}.score", []),
        ("/t{items[:].score.sum()==0}.items.length()", 0),
        ("/t{items[:].length()==0}.items.length()", 0),
        ("/t{texts[:].length()==0}.items.length()", None),
    ],
)
def test_schema_tells_what_an_empty_list_has(source: str, expected: int | list[int] | None) -> None:
    path, _ = _resolve(source)
    assert path.apply({"items": [], "texts": []}) == expected


def test_schema_of_another_channel_does_not_change_results() -> None:
    path = parse_message_path("/t.values[:].length() > 1")
    for type_, values, expected in [
        ("string[]", ["abcd"], [True]),
        ("int32[]", [1, 2], True),
    ]:
        for other in ("string[]", "int32[]"):
            definitions = parse_schema_to_definitions("test_msgs/Other", f"{other} values".encode())
            path.validate(definitions["test_msgs/Other"], definitions)
            assert path.apply({"values": values}) == expected, (type_, other)


def test_function_of_lists_without_values_is_known_from_schema() -> None:
    message = {"items": [{"sizes": []}, {"sizes": []}]}
    assert _resolve("/t.items[:].sizes.max().length()")[0].apply(message) == 0
    assert _resolve("/t.items[:].sizes.max().sum()")[0].apply(message) == 0
