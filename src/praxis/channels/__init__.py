"""Decoupled Channel plane: ChannelRouter, CliChannel, and RemoteBridgeChannel."""

from __future__ import annotations

from praxis.channels.bridge import RemoteBridgeChannel
from praxis.channels.cli_channel import CliChannel
from praxis.channels.router import ChannelRouter

__all__ = [
    "ChannelRouter",
    "CliChannel",
    "RemoteBridgeChannel",
]
