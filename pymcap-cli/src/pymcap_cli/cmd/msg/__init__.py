"""Grouped ``msg`` subcommands: resolve, list, and browse ROS2 messages."""

from cyclopts import App

msg_app = App(
    name="msg",
    help="Resolve, list, and browse ROS2 message definitions.",
)

msg_app.command("pymcap_cli.cmd.msg.def_cmd:msg_def", name="def")
msg_app.command("pymcap_cli.cmd.msg.hash_cmd:msg_hash", name="hash")
msg_app.command("pymcap_cli.cmd.msg.list_cmd:msg_list", name="list")
msg_app.command("pymcap_cli.cmd.msg.search_cmd:msg_search", name="search")
msg_app.command("pymcap_cli.cmd.msg.serve_cmd:msg_serve", name="serve")
