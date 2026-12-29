"""``pymcap-cli index`` — sidecar catalog of MCAP summaries.

Each subcommand lives in its own module; this file is just the
cyclopts assembler. Shared helpers and constants live in
:mod:`pymcap_cli.cmd.index._helpers`.
"""

import logging

from cyclopts import App

logger = logging.getLogger(__name__)

index_app = App(
    name="index",
    help="Maintain a sidecar SQLite catalog of MCAP summaries for fast recovery.",
)

index_app.command("pymcap_cli.cmd.index.scan_cmd:scan_cmd", name="scan")
index_app.command("pymcap_cli.cmd.index.status_cmd:status_cmd", name="status")
index_app.command("pymcap_cli.cmd.index.tree_cmd:tree_cmd", name="tree")
index_app.command("pymcap_cli.cmd.index.query_cmd:query_cmd", name="query")
index_app.command("pymcap_cli.cmd.index.topics_cmd:topics_cmd", name="topics")
index_app.command("pymcap_cli.cmd.index.schemas_cmd:schemas_cmd", name="schemas")
index_app.command("pymcap_cli.cmd.index.duplicates_cmd:duplicates_cmd", name="duplicates")
index_app.command("pymcap_cli.cmd.index.sessions_cmd:sessions_cmd", name="sessions")
index_app.command("pymcap_cli.cmd.index.stats_cmd:stats_cmd", name="stats")
index_app.command("pymcap_cli.cmd.index.errors_cmd:errors_cmd", name="errors")
index_app.command("pymcap_cli.cmd.index.timeline_cmd:timeline_cmd", name="timeline")
index_app.command("pymcap_cli.cmd.index.info_cmd:info_cmd", name="info")
index_app.command("pymcap_cli.cmd.index.migrate_cmd:migrate_cmd", name="migrate")
