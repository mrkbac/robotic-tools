"""Tests for ros_parser._utils — string unescaping and schema parsing utilities."""

from __future__ import annotations

import pytest
from ros_parser._utils import add_msgdef_to_dict, for_each_msgdef_in_schema, unescape_string
from ros_parser.models import MessageDefinition, Type
from ros_parser.ros2_msg.schema_parser import parse_schema_to_definitions

# ---------------------------------------------------------------------------
# unescape_string
# ---------------------------------------------------------------------------


class TestUnescapeString:
    def test_no_escapes(self):
        assert unescape_string("hello world") == "hello world"

    def test_empty(self):
        assert unescape_string("") == ""

    def test_trailing_backslash_is_preserved(self):
        assert unescape_string("trailing\\") == "trailing\\"

    def test_unknown_escape_is_preserved(self):
        assert unescape_string(r"unknown\q") == r"unknown\q"

    def test_newline(self):
        assert unescape_string("line1\\nline2") == "line1\nline2"

    def test_tab(self):
        assert unescape_string("col1\\tcol2") == "col1\tcol2"

    def test_carriage_return(self):
        assert unescape_string("a\\rb") == "a\rb"

    def test_backslash(self):
        assert unescape_string("end\\\\") == "end\\"

    def test_single_quote(self):
        assert unescape_string("\\'hello\\'") == "'hello'"

    def test_double_quote(self):
        assert unescape_string('\\"hello\\"') == '"hello"'

    def test_bell_and_others(self):
        assert unescape_string("\\a\\b\\f\\v") == "\a\b\f\v"

    def test_octal_newline(self):
        # \012 = octal 12 = decimal 10 = newline
        assert unescape_string("\\012") == "\n"

    def test_octal_a(self):
        # \101 = octal 101 = decimal 65 = 'A'
        assert unescape_string("\\101") == "A"

    def test_hex(self):
        # \x41 = hex 41 = decimal 65 = 'A'
        assert unescape_string("\\x41") == "A"

    def test_hex_lowercase(self):
        assert unescape_string("\\x0a") == "\n"

    def test_unicode_4(self):
        # \u0041 = 'A'
        assert unescape_string("\\u0041") == "A"

    def test_unicode_4_non_ascii(self):
        # \u00e9 = 'é'
        assert unescape_string("\\u00e9") == "é"

    def test_unicode_8(self):
        # \U00000041 = 'A'
        assert unescape_string("\\U00000041") == "A"

    def test_unicode_8_emoji(self):
        # \U0001F600 = 😀
        assert unescape_string("\\U0001F600") == "\U0001f600"

    def test_combined(self):
        assert unescape_string("\\t\\x41\\n") == "\tA\n"

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            (r"\\n", r"\n"),
            (r"\\x41", r"\x41"),
            (r"\\'", r"\'"),
            (r"\\\\", r"\\"),
        ],
    )
    def test_escaped_backslash_protects_following_escape(self, source, expected):
        assert unescape_string(source) == expected


# ---------------------------------------------------------------------------
# for_each_msgdef_in_schema
# ---------------------------------------------------------------------------


def _recording_parse(
    calls: list[tuple[str, str | None]],
):
    """Return a parser stub that records the exact callback inputs."""

    def parse(text: str, package: str | None) -> MessageDefinition:
        calls.append((text, package))
        return MessageDefinition(name="", fields_all=[])

    return parse


def _dummy_parse(text: str, package: str | None) -> MessageDefinition:  # noqa: ARG001
    """Minimal parser retained for tests that only inspect callback names."""
    return MessageDefinition(name="", fields_all=[])


class TestForEachMsgdefInSchema:
    def test_single_section(self):
        results: list[tuple[str, str, MessageDefinition]] = []
        calls: list[tuple[str, str | None]] = []
        for_each_msgdef_in_schema(
            "std_msgs/msg/String",
            "string data",
            _recording_parse(calls),
            lambda full, short, md: results.append((full, short, md)),
        )
        assert len(results) == 1
        assert results[0][0] == "std_msgs/msg/String"
        assert results[0][1] == "std_msgs/String"
        assert calls == [("string data", "std_msgs")]

    def test_multiple_sections(self):
        schema = "string data\n===\nMSG: geometry_msgs/msg/Point\nfloat64 x\nfloat64 y\nfloat64 z"
        results: list[tuple[str, str]] = []
        calls: list[tuple[str, str | None]] = []
        for_each_msgdef_in_schema(
            "geometry_msgs/msg/Pose",
            schema,
            _recording_parse(calls),
            lambda full, short, _md: results.append((full, short)),
        )
        assert len(results) == 2
        assert results[0] == ("geometry_msgs/msg/Pose", "geometry_msgs/Pose")
        assert results[1] == ("geometry_msgs/msg/Point", "geometry_msgs/Point")
        assert calls == [
            ("string data", "geometry_msgs"),
            ("float64 x\nfloat64 y\nfloat64 z", "geometry_msgs"),
        ]

    def test_msg_header_parsed(self):
        schema = "float64 x\n=====\nMSG: pkg/msg/Sub\nint32 val"
        results: list[tuple[str, str]] = []
        calls: list[tuple[str, str | None]] = []
        for_each_msgdef_in_schema(
            "pkg/msg/Main",
            schema,
            _recording_parse(calls),
            lambda full, short, _md: results.append((full, short)),
        )
        assert results[1][0] == "pkg/msg/Sub"
        assert results[1][1] == "pkg/Sub"
        assert calls == [("float64 x", "pkg"), ("int32 val", "pkg")]

    def test_ros1_style_name(self):
        """ROS1 names use package/Message without /msg/."""
        results: list[tuple[str, str]] = []
        for_each_msgdef_in_schema(
            "sensor_msgs/Image",
            "uint8[] data",
            _dummy_parse,
            lambda full, short, _md: results.append((full, short)),
        )
        assert results[0][0] == "sensor_msgs/Image"
        assert results[0][1] == "sensor_msgs/Image"

    def test_empty_lines_stripped(self):
        schema = "\n\nstring data\n\n"
        results: list[tuple[str, str]] = []
        calls: list[tuple[str, str | None]] = []
        for_each_msgdef_in_schema(
            "std_msgs/msg/String",
            schema,
            _recording_parse(calls),
            lambda full, short, _md: results.append((full, short)),
        )
        assert len(results) == 1
        assert calls == [("string data", "std_msgs")]

    def test_ros2_schema_nested_message_is_parsed_with_package_context(self):
        schema = (
            "Point position\n===\nMSG: geometry_msgs/msg/Point\nfloat64 x\nfloat64 y\nfloat64 z\n"
        )

        definitions = parse_schema_to_definitions("geometry_msgs/msg/Pose", schema.encode())

        assert definitions["geometry_msgs/msg/Pose"].fields[0].type == Type(
            "Point", package_name="geometry_msgs"
        )
        assert definitions["geometry_msgs/msg/Point"].fields[2].type == Type("float64")

    def test_trailing_separator_does_not_overwrite_last_definition(self):
        schema = b"float64 x\nfloat64 y\n===\n"
        definitions = parse_schema_to_definitions("geometry_msgs/msg/Point", schema)
        assert [f.name for f in definitions["geometry_msgs/msg/Point"].fields] == ["x", "y"]

    def test_comment_before_msg_header_is_parsed(self):
        schema = b"Point p\n===\n# comment before header\nMSG: geometry_msgs/msg/Point\nfloat64 x\n"
        definitions = parse_schema_to_definitions("geometry_msgs/msg/Pose", schema)
        assert [f.name for f in definitions["geometry_msgs/msg/Point"].fields] == ["x"]

    def test_msg_header_text_after_fields_does_not_rename_section(self):
        schema = b"float64 x\nMSG: geometry_msgs/msg/Other\n"
        names: list[str] = []
        for_each_msgdef_in_schema(
            "geometry_msgs/msg/Point",
            schema.decode(),
            lambda _text, _pkg: MessageDefinition(name=None, fields_all=[]),
            lambda full_name, _short, _msgdef: names.append(full_name),
        )
        assert names == ["geometry_msgs/msg/Point"]


# ---------------------------------------------------------------------------
# add_msgdef_to_dict
# ---------------------------------------------------------------------------


class TestAddMsgdefToDict:
    def test_adds_full_and_short_name(self):
        defs: dict[str, MessageDefinition] = {}
        md = MessageDefinition(name="test", fields_all=[])
        add_msgdef_to_dict(defs, "geometry_msgs/msg/Point", "geometry_msgs/Point", md)
        assert "geometry_msgs/msg/Point" in defs
        assert "geometry_msgs/Point" in defs
        assert "Point" in defs

    def test_same_full_and_short(self):
        defs: dict[str, MessageDefinition] = {}
        md = MessageDefinition(name="test", fields_all=[])
        add_msgdef_to_dict(defs, "sensor_msgs/Image", "sensor_msgs/Image", md)
        assert "sensor_msgs/Image" in defs
        assert "Image" in defs
        assert len(defs) == 2  # no duplicate

    def test_msg_name_only_not_overwritten(self):
        defs: dict[str, MessageDefinition] = {}
        md1 = MessageDefinition(name="first", fields_all=[])
        md2 = MessageDefinition(name="second", fields_all=[])
        add_msgdef_to_dict(defs, "pkg1/msg/Header", "pkg1/Header", md1)
        add_msgdef_to_dict(defs, "pkg2/msg/Header", "pkg2/Header", md2)
        # "Header" should still point to md1 (first added)
        assert defs["Header"].name == "first"
        assert defs["pkg2/Header"].name == "second"
