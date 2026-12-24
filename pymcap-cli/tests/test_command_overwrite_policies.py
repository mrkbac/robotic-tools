from pathlib import Path

import cyclopts
import pytest
from pymcap_cli.cli import app
from pymcap_cli.cmd import (
    compress_cmd,
    decompress_cmd,
    filter_cmd,
    merge_cmd,
    process_cmd,
    rechunk_cmd,
    recover_cmd,
)
from pymcap_cli.core.mcap_processor import OverwriteCollisionPolicy

from tests.fixtures.mcap_generator import create_multi_topic_mcap
from tests.helpers import empty_processor_result


def _fake_run_processor(seen: list[OverwriteCollisionPolicy]):
    def fake_run_processor(
        *, files, output, input_options, output_options, cleanup_on_error: bool = False
    ):
        _ = files, input_options, cleanup_on_error
        assert output == Path("out.mcap")
        seen.append(output_options.overwrite_policy)
        # A successful run wrote at least one message; recover exits 0 only when it did.
        return empty_processor_result(message_count=1)

    return fake_run_processor


@pytest.mark.parametrize(
    ("module", "func_name", "kwargs"),
    [
        (compress_cmd, "compress", {"file": "input.mcap", "output": Path("out.mcap")}),
        (
            filter_cmd,
            "filter_cmd",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
        (
            merge_cmd,
            "merge",
            {"files": ["a.mcap", "b.mcap"], "output": Path("out.mcap")},
        ),
        (
            process_cmd,
            "process",
            {"file": ["input.mcap"], "output": Path("out.mcap")},
        ),
        (
            recover_cmd,
            "recover",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
        (
            rechunk_cmd,
            "rechunk",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
    ],
)
def test_commands_pass_force_as_overwrite_policy(module, func_name: str, kwargs, monkeypatch):
    seen: list[OverwriteCollisionPolicy] = []

    monkeypatch.setattr(module, "run_processor", _fake_run_processor(seen))

    exit_code = getattr(module, func_name)(**kwargs, force=True)

    assert exit_code == 0
    assert seen == [OverwriteCollisionPolicy.OVERWRITE]


@pytest.mark.parametrize(
    ("module", "func_name", "kwargs"),
    [
        (compress_cmd, "compress", {"file": "input.mcap", "output": Path("out.mcap")}),
        (
            filter_cmd,
            "filter_cmd",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
        (
            merge_cmd,
            "merge",
            {"files": ["a.mcap", "b.mcap"], "output": Path("out.mcap")},
        ),
        (
            process_cmd,
            "process",
            {"file": ["input.mcap"], "output": Path("out.mcap")},
        ),
        (
            recover_cmd,
            "recover",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
        (
            rechunk_cmd,
            "rechunk",
            {"file": "input.mcap", "output": Path("out.mcap")},
        ),
    ],
)
def test_commands_pass_no_clobber_as_error_policy(module, func_name: str, kwargs, monkeypatch):
    seen: list[OverwriteCollisionPolicy] = []

    monkeypatch.setattr(module, "run_processor", _fake_run_processor(seen))

    exit_code = getattr(module, func_name)(**kwargs, no_clobber=True)

    assert exit_code == 0
    assert seen == [OverwriteCollisionPolicy.ERROR]


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "input.mcap", "-o", "out.mcap"],
        ["filter", "input.mcap", "out.mcap"],
        ["merge", "a.mcap", "b.mcap", "-o", "out.mcap"],
        ["process", "input.mcap", "-o", "out.mcap"],
        ["recover", "input.mcap", "out.mcap"],
        ["rechunk", "input.mcap", "out.mcap"],
    ],
)
def test_commands_reject_force_and_no_clobber(argv: list[str]):
    # --force / --no-clobber mutual exclusion is enforced by the shared OVERWRITE_CONSTRAINT
    # group validator at parse time, before any command body runs.
    with pytest.raises(cyclopts.ValidationError, match="Mutually exclusive"):
        app([*argv, "--force", "--no-clobber"], exit_on_error=False)


def test_rechunk_returns_one_when_processor_raises(monkeypatch):
    def fake_run_processor(*, files, output, input_options, output_options) -> None:
        _ = files, output, input_options, output_options
        raise RuntimeError("boom")

    monkeypatch.setattr(rechunk_cmd, "run_processor", fake_run_processor)

    exit_code = rechunk_cmd.rechunk(file="input.mcap", output=Path("out.mcap"), force=True)

    assert exit_code == 1


def test_filter_cmd_passes_early_bail_option(monkeypatch):
    seen: list[bool] = []

    def fake_run_processor(*, files, output, input_options, output_options):
        _ = files, output, output_options
        seen.append(input_options.is_early_bail_enabled)
        return empty_processor_result()

    monkeypatch.setattr(filter_cmd, "run_processor", fake_run_processor)

    exit_code = filter_cmd.filter_cmd(
        file="input.mcap",
        output=Path("out.mcap"),
        end="100",
        early_bail=True,
        force=True,
    )

    assert exit_code == 0
    assert seen == [True]


@pytest.mark.parametrize("mode", ["compress", "decompress"])
def test_compress_and_decompress_no_clobber_preserve_existing_output(
    mode: str, tmp_path: Path
) -> None:
    in_path = tmp_path / "in.mcap"
    out_path = tmp_path / "existing.mcap"
    in_path.write_bytes(create_multi_topic_mcap(["/lidar_top"], messages_per_topic=1))
    out_path.write_bytes(b"DO_NOT_DELETE")

    if mode == "compress":
        rc = compress_cmd.compress(str(in_path), out_path, no_clobber=True)
    else:
        rc = decompress_cmd.decompress(str(in_path), out_path, no_clobber=True)

    assert rc == 1
    assert out_path.exists()
    assert out_path.read_bytes() == b"DO_NOT_DELETE"
