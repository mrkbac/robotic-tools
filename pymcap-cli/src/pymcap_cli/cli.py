"""Main CLI entry point for pymcap-cli using Cyclopts."""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypeAlias

from cyclopts import App, Group, Parameter
from rich.markup import escape

from pymcap_cli.core.input_handler import set_debug_io_default
from pymcap_cli.log_setup import ERR, setup_logging

CommandFunction: TypeAlias = Callable[..., int]


def _is_installed(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def _unavailable_command(
    function_name: str,
    *,
    message: str,
    install_command: str,
) -> CommandFunction:
    def command(*_tokens: Annotated[str, Parameter(allow_leading_hyphen=True)]) -> int:
        ERR.print(
            "[red]Error:[/red]\n"
            f"{escape(message)}\n"
            "Install with:\n\n"
            f"    {escape(install_command)}\n"
        )
        return 1

    command.__name__ = function_name
    command.__qualname__ = function_name
    command.__doc__ = f"{message}\n\nInstall with:\n\n    {escape(install_command)}"
    return command


def _optional_command(
    import_path: str, *, required_module: str, message: str, install_command: str
) -> str | CommandFunction:
    """Return the lazy import path, or a stub that says which extra to install."""
    if _is_installed(required_module):
        return import_path
    return _unavailable_command(
        import_path.rpartition(":")[2],
        message=message,
        install_command=install_command,
    )


app = App(
    name="pymcap-cli",
    help="CLI tool for slicing and dicing MCAP files.",
    help_format="rich",
    help_on_error=True,
    default_parameter=Parameter(negative_iterable=""),
)

inspect_group = Group("Inspect", sort_key=0)
transform_group = Group("Transform", sort_key=1)


def _add_optional_app(
    import_path: str, *, name: str, required_module: str, message: str, install_command: str
) -> None:
    command = _optional_command(
        import_path,
        required_module=required_module,
        message=message,
        install_command=install_command,
    )
    if isinstance(command, str):
        app.command(command, name=name, group=inspect_group)
        return
    stub = App(name=name, group=inspect_group)
    stub.default(command)
    app.command(stub, name=name)


# Inspect commands — read-only, extract information
_add_optional_app(
    "pymcap_cli.cmd.bridge:bridge_app",
    name="bridge",
    required_module="robo_ws_bridge",
    message="Bridge command requires the 'bridge' extra.",
    install_command="uv add 'pymcap-cli[bridge]'",
)
app.command("pymcap_cli.cmd.cat_cmd:cat", name="cat", group=inspect_group)
app.command("pymcap_cli.cmd.check_cmd:check", name="check", group=inspect_group)
app.command("pymcap_cli.cmd.diag_cmd:diag", name="diag", group=inspect_group)
app.command("pymcap_cli.cmd.doctor_cmd:doctor", name="doctor", group=inspect_group)
app.command("pymcap_cli.cmd.du_cmd:du", name="du", group=inspect_group)
app.command("pymcap_cli.cmd.diff_cmd:diff_cmd", name="diff", group=inspect_group)
app.command("pymcap_cli.cmd.duplicates_cmd:duplicates", name="duplicates", group=inspect_group)
app.command("pymcap_cli.cmd.hash_cmd:hash_mcap", name="hash", group=inspect_group)
app.command("pymcap_cli.cmd.info_cmd:info", name="info", group=inspect_group)
app.command("pymcap_cli.cmd.info_json_cmd:info_json", name="info-json", group=inspect_group)
app.command("pymcap_cli.cmd.msg:msg_app", name="msg", group=inspect_group)
_add_optional_app(
    "pymcap_cli.cmd.index:index_app",
    name="index",
    required_module="xxhash",
    message="Index command requires the 'xxhash' extra "
    "(fingerprint stability requires a single committed hash function).",
    install_command="uv add 'pymcap-cli[xxhash]'",
)
app.command("pymcap_cli.cmd.get_cmd:get_app", name="get", group=inspect_group)
app.command("pymcap_cli.cmd.list_cmd:list_app", name="list", group=inspect_group)
app.command("pymcap_cli.cmd.records_cmd:records", name="records", group=inspect_group)
app.command("pymcap_cli.cmd.tf_get_cmd:tf_get", name="tf-get", group=inspect_group)
app.command("pymcap_cli.cmd.tftree_cmd:tftree", name="tftree", group=inspect_group)
app.command(
    "pymcap_cli.cmd.topic_chunks_cmd:topic_chunks", name="topic-chunks", group=inspect_group
)

# Transform commands — convert, filter, or produce new files
app.command("pymcap_cli.cmd.add_cmd:add_app", name="add", group=transform_group)
app.command("pymcap_cli.cmd.bag2mcap_cmd:bag2mcap", name="bag2mcap", group=transform_group)
app.command("pymcap_cli.cmd.compress_cmd:compress", name="compress", group=transform_group)
app.command("pymcap_cli.cmd.convert_cmd:convert", name="convert", group=transform_group)
app.command("pymcap_cli.cmd.decompress_cmd:decompress", name="decompress", group=transform_group)
app.command("pymcap_cli.cmd.filter_cmd:filter_cmd", name="filter", group=transform_group)
app.command("pymcap_cli.cmd.merge_cmd:merge", name="merge", group=transform_group)
app.command("pymcap_cli.cmd.process_cmd:process", name="process", group=transform_group)
app.command("pymcap_cli.cmd.rechunk_cmd:rechunk", name="rechunk", group=transform_group)
app.command("pymcap_cli.cmd.sort_cmd:sort", name="sort", group=transform_group)
app.command("pymcap_cli.cmd.split_cmd:split", name="split", group=transform_group)
app.command("pymcap_cli.cmd.recover_cmd:recover", name="recover", group=transform_group)
app.command(
    "pymcap_cli.cmd.recover_inplace_cmd:recover_inplace",
    name="recover-inplace",
    group=transform_group,
)
app.command(
    _optional_command(
        "pymcap_cli.cmd.plot_cmd:plot",
        required_module="plotly",
        message="Plot command requires the 'plot' extra.",
        install_command="uv add 'pymcap-cli[plot]'",
    ),
    name="plot",
    group=inspect_group,
)
app.command("pymcap_cli.cmd.export_csv_cmd:export_csv", name="export-csv", group=transform_group)
app.command("pymcap_cli.cmd.export_geo_cmd:export_geo", name="export-geo", group=transform_group)
app.command("pymcap_cli.cmd.export_json_cmd:export_json", name="export-json", group=transform_group)
app.command(
    _optional_command(
        "pymcap_cli.cmd.export_pcd_cmd:export_pcd",
        required_module="mcap_codec_support",
        message="PCD export requires the 'pointcloud' extra.",
        install_command="uv add 'pymcap-cli[pointcloud]'",
    ),
    name="export-pcd",
    group=transform_group,
)
app.command(
    "pymcap_cli.cmd.export_images_cmd:export_images", name="export-images", group=transform_group
)
app.command(
    _optional_command(
        "pymcap_cli.cmd.roscompress_cmd:roscompress",
        required_module="mcap_codec_support",
        message="ROS compression requires the 'video' and 'pointcloud' extras.",
        install_command="uv add 'pymcap-cli[video,pointcloud]'",
    ),
    name="roscompress",
    group=transform_group,
)
app.command(
    _optional_command(
        "pymcap_cli.cmd.rosdecompress_cmd:rosdecompress",
        required_module="mcap_codec_support",
        message="ROS decompression requires the 'video' and 'pointcloud' extras.",
        install_command="uv add 'pymcap-cli[video,pointcloud]'",
    ),
    name="rosdecompress",
    group=transform_group,
)
app.command("pymcap_cli.cmd.tf_export_cmd:tf_export", name="tf-export", group=transform_group)
app.command(
    _optional_command(
        "pymcap_cli.cmd.video_cmd:video",
        required_module="mcap_codec_support",
        message="Video command requires the 'video' extra.",
        install_command="uv add 'pymcap-cli[video]'",
    ),
    name="video",
    group=transform_group,
)


def _normalize_time_filter_tokens(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Expand short time options using ``=`` for Cyclopts compatibility."""
    normalized: list[str] = []
    for token in tokens:
        if token.startswith("-S="):
            normalized.append(f"--start={token[3:]}")
        elif token.startswith("-E="):
            normalized.append(f"--end={token[3:]}")
        else:
            normalized.append(token)
    return tuple(normalized)


def _print_file_not_found(exc: FileNotFoundError) -> None:
    if exc.filename is None:
        ERR.print(f"[red]Error:[/red] {escape(str(exc))}", soft_wrap=True)
        return

    missing_path = Path(str(exc.filename))
    ERR.print(
        f"[red]Error:[/red] File not found: {escape(str(missing_path))}",
        soft_wrap=True,
    )
    mcap_path = Path(f"{missing_path}.mcap")
    if mcap_path.is_file():
        ERR.print(f"Did you mean {escape(str(mcap_path))}?", soft_wrap=True)


@app.meta.default
def launcher(
    *tokens: Annotated[str, Parameter(allow_leading_hyphen=True)],
    verbose: Annotated[
        int,
        Parameter(
            name=["--verbose", "-v"],
            count=True,
            help="Increase log verbosity. -v: DEBUG.",
        ),
    ] = 0,
    quiet: Annotated[
        int,
        Parameter(
            name=["--quiet"],
            count=True,
            help="Decrease log verbosity. Once: WARNING; twice: ERROR.",
        ),
    ] = 0,
    debug_io: Annotated[
        bool,
        Parameter(
            name=["--debug-io"],
            help="Print I/O statistics (read/seek calls, bytes read) for every opened input.",
        ),
    ] = False,
) -> int | None:
    setup_logging(verbose=verbose, quiet=quiet)
    set_debug_io_default(debug_io)
    return app(tokens)


def _import_listed_commands(tokens: list[str]) -> None:
    """Import the commands that a help page or an error message is going to describe.

    Cyclopts can't describe a command that is not imported yet. When the tokens name a single
    command there is nothing to list, and all other commands stay unimported.
    """
    # Flags such as `--help` may stand before, between, or after the names.
    names = [token for token in tokens if not token.startswith("-")]
    _command_chain, apps, _unused_tokens = app.parse_commands(names)
    apps[-1].resolved_commands()


def main() -> None:
    sys.argv[1:] = _normalize_time_filter_tokens(tuple(sys.argv[1:]))
    _import_listed_commands(sys.argv[1:])
    try:
        app.meta()
    except FileNotFoundError as exc:
        _print_file_not_found(exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
