"""Typed async pub/sub event bus for real-time state, robot, and avatar events."""
from __future__ import annotations

import asyncio
from typing import Any


class EventBus:
    """In-memory async pub/sub bus with bounded per-subscriber queues (never blocks publishers)."""

    def __init__(self, *, max_queue_size: int = 128) -> None:
        self._max_queue_size = max(1, int(max_queue_size))
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish_nowait(self, event: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:
                    dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def publish(self, event: dict[str, Any]) -> None:
        self.publish_nowait(event)

    broadcast = publish
