"""Commands for inspecting, monitoring, and moving live Foxglove bridge data.

Submodules are named identically to the functions they export. To avoid
shadowing those modules, command functions are not re-exported here; callers
should import directly from the submodules.
"""

from cyclopts import App

bridge_app = App(
    name="bridge",
    help="Inspect, monitor, record, play, or serve Foxglove WebSocket data.",
    help_format="rich",
)
bridge_app.command("pymcap_cli.cmd.bridge.info:info", name="info")
bridge_app.command("pymcap_cli.cmd.bridge.check:check", name="check")
bridge_app.command("pymcap_cli.cmd.bridge.record:record", name="record")
bridge_app.command("pymcap_cli.cmd.bridge.play:play", name="play")
bridge_app.command("pymcap_cli.cmd.bridge.serve:serve", name="serve")
bridge_app.command("pymcap_cli.cmd.bridge.cat:cat", name="cat")
bridge_app.command("pymcap_cli.cmd.bridge.hz:hz", name="hz")
bridge_app.command("pymcap_cli.cmd.bridge.bw:bw", name="bw")
bridge_app.command("pymcap_cli.cmd.bridge.stats:stats", name="stats")
bridge_app.command("pymcap_cli.cmd.bridge.delay:delay", name="delay")
bridge_app.command("pymcap_cli.cmd.bridge.tf:tf", name="tf")
bridge_app.command("pymcap_cli.cmd.bridge.diag:diag", name="diag")
bridge_app.command("pymcap_cli.cmd.bridge.call:call", name="call")
bridge_app.command("pymcap_cli.cmd.bridge.pub:pub", name="pub")
bridge_app.command("pymcap_cli.cmd.bridge.params:params", name="params")
bridge_app.command("pymcap_cli.cmd.bridge.fetch:fetch", name="fetch")
bridge_app.command("pymcap_cli.cmd.bridge.proxy:proxy", name="proxy")

__all__ = ["bridge_app"]
