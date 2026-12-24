"""In-memory store for indexed documents, keyed by session id.

Each indexed PDF lives for IDLE_TTL after its last use, then is dropped so a
long-running public demo does not grow without bound.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

IDLE_TTL_SECONDS = 60 * 60          # drop a session idle for an hour
MAX_SESSIONS = 40                   # and cap total sessions held


@dataclass
class Session:
    vectorstore: Any
    qa_bundle: Any
    filename: str
    pages: int
    chunks: int
    top_k: int
    model: str
    last_used: float = field(default_factory=time.time)


class SessionStore:
    def __init__(self) -> None:
        self._data: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _evict(self) -> None:
        now = time.time()
        for sid in [s for s, v in self._data.items()
                    if now - v.last_used > IDLE_TTL_SECONDS]:
            self._data.pop(sid, None)
        while len(self._data) > MAX_SESSIONS:
            oldest = min(self._data, key=lambda s: self._data[s].last_used)
            self._data.pop(oldest, None)

    def put(self, session: Session) -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self._data[sid] = session
            self._evict()
        return sid

    def get(self, sid: str) -> Session | None:
        with self._lock:
            session = self._data.get(sid)
            if session is not None:
                session.last_used = time.time()
            return session

    def drop(self, sid: str) -> bool:
        with self._lock:
            return self._data.pop(sid, None) is not None


store = SessionStore()
