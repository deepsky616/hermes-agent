"""TDD tests for typing indicator bug — typing shows forever when no text arrives.

Bug: GatewayStreamConsumer sends typing indicator on stream start, but when
the model produces no visible text (e.g., only think/reasoning blocks, or an
immediate tool call), the typing indicator is never stopped and hangs forever.
"""
import asyncio
from unittest.mock import MagicMock, AsyncMock
import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig


class MockAdapter:
    """Minimal adapter for testing typing indicator behavior."""

    def __init__(self):
        self.typing_sent = False
        self.typing_stopped = False
        self.chat_id = "test_chat_123"

    async def send_typing(self, chat_id: str, metadata=None):
        self.typing_sent = True

    async def stop_typing(self, chat_id: str, metadata=None):
        self.typing_stopped = True

    async def send(self, chat_id: str, content: str, metadata=None, reply_to=None):
        return MagicMock(success=True, message_id="msg_1")

    async def edit_message(self, chat_id: str, message_id: str, content: str, metadata=None, finalize: bool = False):
        return MagicMock(success=True)

    def truncate_message(self, content: str, limit: int, len_fn=None):
        return [content]

    def _message_id_for_typing(self, thread_id=None):
        return None

    def _metadata_thread_id(self, metadata):
        return None


class TestTypingIndicatorNeverStops:
    """Tests for the \"typing forever\" bug.

    These tests verify that the typing indicator is properly stopped in all
    code paths that exit the run() loop: normal completion, segment break,
    cancellation, and errors.
    """

    @pytest.mark.asyncio
    async def test_typing_stops_when_stream_done_with_no_text(self):
        """Typing indicator must stop even when stream ends with zero visible text."""
        adapter = MockAdapter()
        config = StreamConsumerConfig()
        consumer = GatewayStreamConsumer(adapter, adapter.chat_id, config)

        # Simulate: stream starts → immediately finishes with no text
        async def run_and_finish():
            task = asyncio.create_task(consumer.run())
            await asyncio.sleep(0.1)  # let run() start
            consumer.finish()
            await task

        await run_and_finish()

        # Typing should have been sent AND stopped
        # Note: typing is only sent when ACTUAL TEXT (not just queue markers) arrives
        assert adapter.typing_stopped, (
            "Typing indicator must be stopped even when no text was produced. "
            "This is the 'typing forever' bug."
        )

    @pytest.mark.asyncio
    async def test_typing_stops_on_segment_break_with_no_text(self):
        """Typing must stop when segment break arrives before any visible text."""
        adapter = MockAdapter()
        config = StreamConsumerConfig()
        consumer = GatewayStreamConsumer(adapter, adapter.chat_id, config)

        async def run_and_segment_break():
            task = asyncio.create_task(consumer.run())
            await asyncio.sleep(0.1)
            consumer.on_segment_break()  # signal tool boundary with no text before it
            await asyncio.sleep(0.1)
            consumer.finish()
            await task

        await run_and_segment_break()

        # Typing is only sent when actual text arrives; but it must be stopped
        # when the stream ends, regardless of whether any text was visible.
        assert adapter.typing_stopped, (
            "Typing must stop when segment break arrives before any visible text"
        )

    @pytest.mark.asyncio
    async def test_typing_stops_when_only_think_blocks_received(self):
        """Typing must stop when only <think> blocks arrive (no visible text)."""
        adapter = MockAdapter()
        config = StreamConsumerConfig()
        consumer = GatewayStreamConsumer(adapter, adapter.chat_id, config)

        async def run_with_think_only():
            task = asyncio.create_task(consumer.run())
            await asyncio.sleep(0.05)
            # Send only think block content — no visible text
            consumer.on_delta("<think> reasoning content only</think>")
            await asyncio.sleep(0.05)
            consumer.finish()
            await task

        await run_with_think_only()

        assert adapter.typing_stopped, (
            "Typing must stop even when only think blocks arrive and no text is visible"
        )

    @pytest.mark.asyncio
    async def test_typing_stops_on_cancel_error(self):
        """Typing must stop when the run loop is cancelled."""
        adapter = MockAdapter()
        config = StreamConsumerConfig()
        consumer = GatewayStreamConsumer(adapter, adapter.chat_id, config)

        async def run_and_cancel():
            task = asyncio.create_task(consumer.run())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        await run_and_cancel()

        # Typing must be stopped when the run loop is cancelled
        assert adapter.typing_stopped, (
            "Typing must be stopped when the run loop is cancelled"
        )