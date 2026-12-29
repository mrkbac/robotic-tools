from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import override

from pymcap_cli.core.processors.base import (
    ChunkContext,
    ChunkDecision,
    InputProcessor,
    MessageScope,
)

if TYPE_CHECKING:
    from small_mcap import Chunk, LazyChunk


class VerifyChunksProcessor(InputProcessor):
    """Checks every chunk before it is copied, so that damaged ones are dropped."""

    @override
    def message_scope(self, context: ChunkContext) -> MessageScope:
        return MessageScope.none()

    @override
    def on_chunk(self, context: ChunkContext, chunk: Chunk | LazyChunk) -> ChunkDecision:
        return ChunkDecision.DECODE_VERIFY
