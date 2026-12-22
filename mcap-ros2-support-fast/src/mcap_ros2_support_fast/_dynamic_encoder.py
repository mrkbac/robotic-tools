import array
import struct
import sys
from typing import Any, Literal, cast

from mcap_ros2_support_fast.code_writer import CodeWriter

from ._cdr import CDR_HEADER_BIG_ENDIAN, CDR_HEADER_LITTLE_ENDIAN, CDR_HEADER_SIZE
from ._plans import (
    TYPE_INFO,
    ActionType,
    EncoderFunction,
    PlanAction,
    PlanList,
    TypeId,
)

_NP_DTYPE_FOR_CODE: dict[str, str] = {
    "b": "i1",
    "B": "u1",
    "h": "i2",
    "H": "u2",
    "i": "i4",
    "I": "u4",
    "l": "i4",
    "L": "u4",
    "q": "i8",
    "Q": "u8",
    "f": "f4",
    "d": "f8",
    "?": "?",
}
_NATIVE_ENDIANNESS = "<" if sys.byteorder == "little" else ">"

# Numpy availability is fixed at import time, so we specialize the helpers once
# rather than checking `_np is not None` on every call.
try:
    import numpy as np
except ImportError:
    _np: Any = None

    def _to_packed_bytes(
        value: Any, code: str, endianness: str = "<", expected_length: int | None = None
    ) -> bytes:
        """Pack an array-like value into raw bytes for `code` (no-numpy build)."""
        if code == "?":
            packed_bytes = bytes(1 if item else 0 for item in value)
            if expected_length is not None and len(packed_bytes) != expected_length:
                raise ValueError(
                    f"fixed array expected {expected_length} elements, got {len(packed_bytes)}"
                )
            return packed_bytes
        packed = array.array(code, value)
        if expected_length is not None and len(packed) != expected_length:
            raise ValueError(f"fixed array expected {expected_length} elements, got {len(packed)}")
        if code not in {"b", "B"} and endianness != _NATIVE_ENDIANNESS:
            packed.byteswap()
        return packed.tobytes()

    def _array_length(value: Any) -> int:
        """Return the number of serialized primitive elements (no-numpy build)."""
        return len(value)

else:
    _np = np
    _ndarray: type = np.ndarray

    def _to_packed_bytes(
        value: Any, code: str, endianness: str = "<", expected_length: int | None = None
    ) -> bytes:
        """Pack an array-like value into bytes for `code` and `endianness`.

        Fast path for `numpy.ndarray` (any shape/dtype): cast to matching dtype,
        flatten, then `tobytes()`. Falls back to `array.array(code, value).tobytes()`,
        which accepts list, tuple, and any duck-typed iterable.
        """
        if isinstance(value, _ndarray):
            actual_length = int(value.size)
            if expected_length is not None and actual_length != expected_length:
                raise ValueError(
                    f"fixed array expected {expected_length} elements, got {actual_length}"
                )
            packed_array = np.ascontiguousarray(value, dtype=_NP_DTYPE_FOR_CODE[code]).ravel()
            if endianness == _NATIVE_ENDIANNESS:
                return packed_array.tobytes()
            if code not in {"b", "B", "?"}:
                packed_array = packed_array.byteswap()
            return packed_array.tobytes()
        if code == "?":
            packed_bytes = bytes(1 if item else 0 for item in value)
            if expected_length is not None and len(packed_bytes) != expected_length:
                raise ValueError(
                    f"fixed array expected {expected_length} elements, got {len(packed_bytes)}"
                )
            return packed_bytes
        packed = array.array(code, value)
        if expected_length is not None and len(packed) != expected_length:
            raise ValueError(f"fixed array expected {expected_length} elements, got {len(packed)}")
        if code not in {"b", "B"} and endianness != _NATIVE_ENDIANNESS:
            packed.byteswap()
        return packed.tobytes()

    def _array_length(value: Any) -> int:
        """Return the number of serialized primitive elements in an array-like value."""
        if isinstance(value, _ndarray):
            return int(value.size)
        return len(value)


def _get_field(obj: Any, f: str, default: Any) -> Any:
    """Get field from object (dict or attribute) with default.

    Returns default when the attribute is missing or None.
    """
    if isinstance(obj, dict):
        value = obj.get(f, default)
        return default if value is None else value
    value = getattr(obj, f, default)
    return default if value is None else value


def _default_value_from_type(type_id: TypeId) -> Any:
    """Get the default value for a given TypeId."""
    if type_id == TypeId.STRING:
        return ""

    if type_id == TypeId.BOOL:
        return False
    if type_id in {TypeId.FLOAT32, TypeId.FLOAT64}:
        return 0.0
    return 0


class EncoderGeneratorFactory:
    """Factory class for generating encoder code with managed state."""

    def __init__(self, plan: PlanList, *, endianness: Literal["<", ">"] = "<") -> None:
        self.plan = plan
        self.endianness = endianness  # '<' for little-endian, '>' for big-endian
        self.name_counter = 0
        self.struct_patterns: dict[str, str] = {}
        self.code = CodeWriter()
        # Collect all required types and classes during generation
        self.message_classes: set[type] = set()
        self.current_alignment = 8  # perfect alignment at the start
        # Opt 4: Static offset tracking — mirrors decoder pattern
        # When not None, we know the exact byte position at compile time
        self.static_offset: int | None = None

    def generate_var_name(self) -> str:
        """Generate a unique variable name."""
        self.name_counter += 1
        return f"_v{self.name_counter}"

    def get_struct_pattern_var_name(self, pattern: str) -> str:
        """Get or create a variable name for a struct pattern."""
        if pattern not in self.struct_patterns:
            safe_name = (
                pattern.replace("<", "le_")
                .replace(">", "be_")
                .replace(" ", "_")
                .replace("?", "bool")
            )
            # Add encoder prefix to prevent conflicts with decoder patterns
            self.struct_patterns[pattern] = f"_e_{safe_name}"
        return self.struct_patterns[pattern]

    def _ensure_dynamic(self) -> None:
        """Transition from static to dynamic offset tracking if needed."""
        if self.static_offset is not None:
            self.code.append(f"_offset = {self.static_offset}")
            self.static_offset = None

    def generate_alignment(self, size: int, condition: str | None = None) -> None:
        """Generate optimized alignment code for a given size requirement.

        Alignment is calculated from the start of the CDR payload (after the 4-byte header),
        not from the absolute offset 0.
        """
        if self.current_alignment >= size:
            self.current_alignment = size
            return
        self.current_alignment = size
        if size > 1 and size in (2, 4, 8):
            mask = size - 1
            if self.static_offset is not None:
                # Compile-time alignment: compute padding, emit literal bytes
                payload_offset = self.static_offset - CDR_HEADER_SIZE
                pad = (size - (payload_offset & mask)) & mask
                if pad > 0:
                    pad_bytes = b"\x00" * pad
                    self.code.append(f"_buffer += {pad_bytes!r}")
                    self.static_offset += pad
            else:
                # Align based on payload offset (subtract 4 for CDR header)
                lines = [
                    f"_pad = ({size} - ((_offset - 4) & {mask})) & {mask}",
                    "_buffer += _PADS[_pad]",
                    "_offset += _pad",
                ]
                if condition is None:
                    for line in lines:
                        self.code.append(line)
                else:
                    with self.code.indent(f"if {condition}:"):
                        for line in lines:
                            self.code.append(line)

    def reset_alignment(self, initial: int = 0) -> None:
        """Reset the current alignment to zero."""
        self.current_alignment = initial

    def generate_primitive_writer(self, value_expr: str, type_id: TypeId) -> None:
        """Generate the writer code for a given TypeId."""
        if type_id in {TypeId.UINT8, TypeId.BYTE, TypeId.CHAR}:
            self.generate_alignment(1)
            self.code.append(f"_buffer.append({value_expr})")
            if self.static_offset is not None:
                self.static_offset += 1
            else:
                self.code.append("_offset += 1")

        elif type_id == TypeId.STRING:
            # String is variable-length, must transition to dynamic
            self._ensure_dynamic()
            self.code.append(f"_str_bytes = {value_expr}.encode()")
            self.code.append("_str_size = len(_str_bytes) + 1")  # +1 for null terminator
            self.generate_primitive_writer("_str_size", TypeId.UINT32)
            self.code.append("_buffer += _str_bytes")
            self.code.append("_buffer.append(0)")  # null terminator
            self.code.append("_offset += _str_size")
            self.reset_alignment()  # After string unknown position readjustment
        elif type_id == TypeId.WSTRING:
            self._ensure_dynamic()
            self.code.append("raise NotImplementedError('wstring not implemented')")
        # Standard struct-based types
        elif struct_name := TYPE_INFO.get(type_id):
            struct_size = struct.calcsize(struct_name)
            self.generate_alignment(struct_size)

            pattern = f"{self.endianness}{struct_name}"
            pattern_var = self.get_struct_pattern_var_name(pattern)
            self.code.append(f"_buffer += {pattern_var}({value_expr})")
            if self.static_offset is not None:
                self.static_offset += struct_size
            else:
                self.code.append(f"_offset += {struct_size}")
        else:
            raise NotImplementedError(f"Unsupported type: {type_id}")

    def _emit_fixed_length_check(self, value_expr: str, array_size: int) -> None:
        """Emit a runtime check that ``len(value) == array_size``, raising ValueError otherwise."""
        len_var = self.generate_var_name()
        self.code.append(f"{len_var} = _array_length({value_expr})")
        with self.code.indent(f"if {len_var} != {array_size}:"):
            self.code.append(
                "raise ValueError("
                f"f'fixed array expected {array_size} elements, got {{{len_var}}}'"
                ")"
            )

    def generate_primitive_array_writer(
        self, value_expr: str, type_id: TypeId, array_size: int | None, is_upper_bound: bool = False
    ) -> None:
        """Generate code for primitive array fields."""
        is_string_like = type_id in {TypeId.STRING, TypeId.WSTRING}
        is_byte_like = type_id in {TypeId.UINT8, TypeId.BYTE, TypeId.CHAR}
        fixed_size: int | None = None if is_upper_bound else array_size

        # Byte arrays use runtime len() rather than a compile-time offset.
        needs_dynamic = fixed_size is None or is_string_like or is_byte_like
        if needs_dynamic:
            self._ensure_dynamic()

        if fixed_size is None:
            length_expr = f"len({value_expr})" if is_string_like else f"_array_length({value_expr})"
            len_var = self.generate_var_name()
            self.code.append(f"{len_var} = {length_expr}")
            if is_upper_bound and array_size is not None:
                with self.code.indent(f"if {len_var} > {array_size}:"):
                    self.code.append(
                        "raise ValueError("
                        f"f'bounded array expected at most {array_size} elements, "
                        f"got {{{len_var}}}'"
                        ")"
                    )
            self.generate_primitive_writer(len_var, TypeId.UINT32)

        if type_id == TypeId.STRING:
            if fixed_size is not None:
                self._emit_fixed_length_check(value_expr, fixed_size)
            random_i = self.generate_var_name()

            self.reset_alignment()  # After string unknown position readjustment
            with self.code.indent(f"for {random_i} in {value_expr}:"):
                self.code.append(f"_str_bytes = {random_i}.encode()")
                self.code.append("_str_size = len(_str_bytes) + 1")  # +1 for null terminator
                self.generate_primitive_writer("_str_size", TypeId.UINT32)
                self.code.append("_buffer += _str_bytes")
                self.code.append("_buffer.append(0)")  # null terminator
                self.code.append("_offset += _str_size")
            self.reset_alignment()
        elif type_id == TypeId.WSTRING:
            self.code.append("raise NotImplementedError('wstring not implemented')")

        elif is_byte_like:
            if fixed_size is not None:
                self._emit_fixed_length_check(value_expr, fixed_size)
            with self.code.indent(f"if isinstance({value_expr}, memoryview):"):
                with self.code.indent(
                    f"if {value_expr}.itemsize != 1 or {value_expr}.ndim != 1 "
                    f"or not {value_expr}.contiguous:"
                ):
                    self.code.append(
                        "raise ValueError("
                        "'byte-array memoryview must be contiguous with itemsize 1'"
                        ")"
                    )
                self.code.append(f"_buffer += {value_expr}")
            with self.code.indent(f"elif isinstance({value_expr}, (bytes, bytearray)):"):
                self.code.append(f"_buffer += {value_expr}")
            with self.code.indent(f"elif isinstance({value_expr}, (list, tuple)):"):
                self.code.append(f"_buffer += bytes({value_expr})")
            with self.code.indent("else:"):
                self.code.append(f"_buffer += _to_packed_bytes({value_expr}, 'B')")
            if fixed_size is not None:
                self.code.append(f"_offset += {fixed_size}")
            else:
                self.code.append(f"_offset += _array_length({value_expr})")
            self.reset_alignment()  # After string unknown position readjustment
        else:
            struct_name = TYPE_INFO[type_id]
            struct_size = struct.calcsize(struct_name)

            if fixed_size is not None:
                self.generate_alignment(struct_size)
                pattern = f"{self.endianness}{fixed_size}{struct_name}"
                pattern_var = self.get_struct_pattern_var_name(pattern)
                with self.code.indent(
                    f"if isinstance({value_expr}, (bytes, bytearray, memoryview)):"
                ):
                    self.code.append(
                        "raise ValueError("
                        "'raw byte buffers are only supported for uint8, byte, and char arrays'"
                        ")"
                    )
                with self.code.indent(f"elif isinstance({value_expr}, (list, tuple)):"):
                    self._emit_fixed_length_check(value_expr, fixed_size)
                    self.code.append(f"_buffer += {pattern_var}(*{value_expr})")
                with self.code.indent("else:"):
                    self.code.append(
                        f"_buffer += _to_packed_bytes({value_expr}, "
                        f"'{struct_name}', {self.endianness!r}, {fixed_size})"
                    )
                if self.static_offset is not None:
                    self.static_offset += fixed_size * struct_size
                else:
                    self.code.append(f"_offset += {fixed_size * struct_size}")
            else:
                array_len_var = self.generate_var_name()
                self.code.append(f"{array_len_var} = _array_length({value_expr})")
                self.generate_alignment(struct_size, condition=f"{array_len_var} > 0")
                with self.code.indent(f"if {array_len_var} > 0:"):
                    with self.code.indent(
                        f"if isinstance({value_expr}, (bytes, bytearray, memoryview)):"
                    ):
                        self.code.append(
                            "raise ValueError("
                            "'raw byte buffers are only supported for uint8, byte, and char arrays'"
                            ")"
                        )
                    with self.code.indent("else:"):
                        self.code.append(
                            f"_buffer += _to_packed_bytes({value_expr}, "
                            f"'{struct_name}', {self.endianness!r})"
                        )
                self.code.append(f"_offset += {array_len_var} * {struct_size}")
                self.reset_alignment()

    def generate_complex_array_writer(
        self, array_var: str, plan: PlanList, array_size: int | None, is_upper_bound: bool = False
    ) -> None:
        """Generate code for complex array fields."""
        # Complex arrays always need dynamic offset tracking
        if array_size is not None and not is_upper_bound:
            self._emit_fixed_length_check(array_var, array_size)
        self._ensure_dynamic()

        # Bounded arrays (<=N) and dynamic arrays ([]) both write length prefix
        if array_size is None or is_upper_bound:
            len_var = self.generate_var_name()
            self.code.append(f"{len_var} = len({array_var})")
            if is_upper_bound and array_size is not None:
                with self.code.indent(f"if {len_var} > {array_size}:"):
                    self.code.append(
                        "raise ValueError("
                        f"f'bounded array expected at most {array_size} elements, "
                        f"got {{{len_var}}}'"
                        ")"
                    )
            self.generate_primitive_writer(len_var, TypeId.UINT32)

        random_i = self.generate_var_name()
        self.reset_alignment()  # Need to reset alignment at the start of loops
        with self.code.indent(f"for {random_i} in {array_var}:"):
            # Use the loop variable directly as the base for nested accesses
            self.generate_plan_writer(random_i, plan)
        self.reset_alignment()  # Loop may execute 0 times (dynamic/bounded arrays)

    def generate_primitive_group_writer(
        self, parent_var: str, targets: list[tuple[str, TypeId, Any]]
    ) -> None:
        """Generate code for a group of primitive fields."""
        struct_format = "".join(TYPE_INFO[field_type] for _, field_type, _ in targets)
        struct_size = struct.calcsize(f"{self.endianness}{struct_format}")
        pattern = f"{self.endianness}{struct_format}"

        # Align to the first type
        first_type_size = struct.calcsize(f"{self.endianness}{TYPE_INFO[targets[0][1]]}")
        self.generate_alignment(first_type_size)

        field_values = []
        for name, typeid, default_val in targets:
            if typeid != TypeId.PADDING:
                field_var = self.generate_var_name()
                default = default_val
                if default is None:
                    default = _default_value_from_type(typeid)
                self.code.append(f"{field_var} = _get_field({parent_var}, '{name}', {default!r})")
                field_values.append(field_var)

        struct_var = self.get_struct_pattern_var_name(pattern)
        self.code.append(f"_buffer += {struct_var}({', '.join(field_values)})")
        if self.static_offset is not None:
            self.static_offset += struct_size
        else:
            self.code.append(f"_offset += {struct_size}")

        last_size = struct.calcsize(f"<{TYPE_INFO[targets[-1][1]]}")
        self.reset_alignment(last_size)

    def generate_type_writer(self, parent_var: str, step: PlanAction) -> None:
        """Generate code for a single plan action."""
        if step.type == ActionType.PRIMITIVE:
            field_var = self.generate_var_name()
            default = step.default_value
            if default is None:
                default = _default_value_from_type(step.data)
            self.code.append(
                f"{field_var} = _get_field({parent_var}, '{step.target}', {default!r})"
            )
            self.generate_primitive_writer(field_var, step.data)
        elif step.type == ActionType.PRIMITIVE_ARRAY:
            field_var = self.generate_var_name()
            array_default = step.default_value if step.default_value is not None else []
            self.code.append(
                f"{field_var} = _get_field({parent_var}, '{step.target}', {array_default!r})"
            )
            self.generate_primitive_array_writer(
                field_var, step.data, step.size, step.is_upper_bound
            )
        elif step.type == ActionType.PRIMITIVE_GROUP:
            self.generate_primitive_group_writer(parent_var, step.targets)
        elif step.type == ActionType.COMPLEX:
            field_var = self.generate_var_name()
            # Complex types don't have defaults - they must exist
            self.code.append(f"{field_var} = _get_field({parent_var}, '{step.target}', None)")
            self.generate_plan_writer(field_var, step.plan)
        elif step.type == ActionType.COMPLEX_ARRAY:
            field_var = self.generate_var_name()
            # Complex arrays default to empty list
            self.code.append(f"{field_var} = _get_field({parent_var}, '{step.target}', [])")
            self.generate_complex_array_writer(field_var, step.plan, step.size, step.is_upper_bound)
        else:
            raise ValueError(f"Unknown action type: {step}")

    def generate_plan_writer(self, base_var: str, plan: PlanList) -> None:
        """Generate code for a complete plan."""
        target_type, fields = plan
        self.message_classes.add(target_type)

        # Handle empty message case (ROS 2 structure_needs_at_least_one_member)
        if not fields:
            self.code.append("_buffer.append(0)  # structure_needs_at_least_one_member")
            if self.static_offset is not None:
                self.static_offset += 1
            else:
                self.code.append("_offset += 1")
            self.reset_alignment()
            return

        for field in fields:
            self.generate_type_writer(base_var, field)

    def generate_encoder_code(self, func_name: str) -> str:
        """Generate Python source code for an encoder function"""
        with self.code.indent(f"def {func_name}(message):"):
            # Add CDR header inline (4 bytes: endianness + padding)
            cdr_header = (
                CDR_HEADER_LITTLE_ENDIAN if self.endianness == "<" else CDR_HEADER_BIG_ENDIAN
            )
            self.code.append(f"_buffer = bytearray({cdr_header!r})")

            # Start in static offset mode at position 4 (after CDR header)
            self.static_offset = CDR_HEADER_SIZE

            # Generate the main encoding code first to collect all types
            self.generate_plan_writer("message", self.plan)

            self.code.append("return memoryview(_buffer)")

        return str(self.code)

    def create_namespace(self) -> dict[str, Any]:
        """Create the execution namespace with all required functions and classes."""

        namespace: dict[str, Any] = {
            "_get_field": _get_field,
            "_array_length": _array_length,
            "_to_packed_bytes": _to_packed_bytes,
            "_PADS": (
                b"",
                b"\x00",
                b"\x00\x00",
                b"\x00\x00\x00",
                b"\x00\x00\x00\x00",
                b"\x00\x00\x00\x00\x00",
                b"\x00\x00\x00\x00\x00\x00",
                b"\x00\x00\x00\x00\x00\x00\x00",
            ),
            "struct": struct,  # Add struct module for vectorized array packing
            "array": array,  # Add array module for optimized array encoding
            # Limit builtins for security
            "__builtins__": {
                "bytearray": bytearray,
                "bytes": bytes,
                "list": list,
                "memoryview": memoryview,
                "tuple": tuple,
                "isinstance": isinstance,
                "len": len,
                "min": min,
                "range": range,
                "NotImplementedError": NotImplementedError,
                "ValueError": ValueError,
            },
        }

        # Add struct pattern variables directly (no 'g' suffix needed anymore)
        for pattern, var_name in self.struct_patterns.items():
            namespace[var_name] = struct.Struct(pattern).pack

        # Add message classes
        for msg_class in self.message_classes:
            namespace[msg_class.__name__] = msg_class

        return namespace


def create_encoder(plan: PlanList) -> EncoderFunction:
    """Create an encoder function from an execution plan using code generation.

    This generates optimized Python code for the specific plan, eliminating
    all dispatch overhead and function call overhead.

    Optimizations applied:
    - Opt 3: Simplified _get_field (no sentinel/None check)
    - Opt 4: Static offset tracking (skip _offset/_pad for fixed-size prefix)
    """
    factory = EncoderGeneratorFactory(plan)
    target_type_name = f"encoder_{plan[0].__name__}_main"
    code = factory.generate_encoder_code(target_type_name)
    namespace = factory.create_namespace()

    exec(code, namespace)  # noqa: S102
    return cast("EncoderFunction", namespace[target_type_name])
