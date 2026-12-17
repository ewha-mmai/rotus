# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Local code-execution server for JupyterTool, backed by a fixed-size pool of Jupyter kernels.

Usage:
    python -m verl.tools.utils.local_kernel_pool_server --host 127.0.0.1 --port 28950 --workers 16 --max_sessions 224
"""
import argparse
import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from verl.tools.utils.local_jupyter_session import LocalJupyterSession
from verl.tools.utils.rss_guarded_session import RSSGuardedSession

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class RunJupyterRequest(BaseModel):
    session_id: str
    code: str
    timeout: Optional[float] = None


class ClearSessionRequest(BaseModel):
    session_id: str


class KernelPool:
    """Fixed-capacity, LRU-evicted pool of long-lived kernels."""

    def __init__(
        self,
        max_sessions: int,
        num_workers: int,
        kernel_timeout: float,
        kernel_memory_limit_mb: Optional[int] = None,
        creation_workers: int = 4,
        creation_stall_timeout: float = 120.0,
        kernel_rss_limit_mb: int = 10240,
        kernel_rss_check_interval: float = 0.5,
    ):
        if kernel_rss_limit_mb < 0 or kernel_rss_check_interval <= 0:
            raise ValueError("RSS limit must be nonnegative and interval must be positive")
        self.kernel_rss_limit_bytes = kernel_rss_limit_mb * 1024**2
        self.kernel_rss_check_interval = kernel_rss_check_interval
        self._monitor_stop = threading.Event()
        self.max_sessions = max_sessions
        self.kernel_timeout = kernel_timeout
        self.kernel_memory_limit_mb = kernel_memory_limit_mb
        self.sessions: "OrderedDict[str, LocalJupyterSession]" = OrderedDict()
        self._lock = threading.Lock()
        # Sessions being created; concurrent requests for the same session wait on the event
        self._creating: dict[str, threading.Event] = {}
        self._creating_started: dict[str, float] = {}
        # Limits concurrent kernel startups
        self._creation_slots = threading.BoundedSemaphore(creation_workers)
        self.creation_workers = creation_workers
        self.creation_stall_timeout = creation_stall_timeout
        self.executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="kernel_worker")
        self._monitor = threading.Thread(target=self._monitor_rss, name="kernel_rss_guard", daemon=True)
        self._monitor.start()
        logger.info(
            "KernelPool ready: max_sessions=%s, workers=%s, creation_workers=%s",
            max_sessions, num_workers, creation_workers,
        )

    def _monitor_rss(self):
        while not self._monitor_stop.wait(self.kernel_rss_check_interval):
            if not self.kernel_rss_limit_bytes:
                continue
            with self._lock:
                sessions = list(self.sessions.values())
            for session in sessions:
                try:
                    session.check_rss(self.kernel_rss_limit_bytes)
                except Exception:
                    logger.exception("RSS monitor failed for session %s", session.session_id)

    def close(self):
        self._monitor_stop.set()
        self._monitor.join()
        self.executor.shutdown(wait=True)
        with self._lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for session in sessions:
            session.close()

    def _evict_lru_locked(self):
        """Detach an LRU session under the pool lock; caller closes it outside."""
        if len(self.sessions) < self.max_sessions:
            return None
        lru_id, lru_session = self.sessions.popitem(last=False)
        logger.info(f"Pool full ({self.max_sessions}); evicting LRU session {lru_id}")
        return lru_session

    @staticmethod
    def _close_session(session):
        if session is not None:
            try:
                session.close()
            except Exception:
                logger.exception("Error closing detached kernel session")

    def _get_or_create_sync(self, session_id: str) -> LocalJupyterSession:
        """Blocking; call from a worker thread."""
        while True:
            aborted_session = None
            with self._lock:
                if session_id in self.sessions and self.sessions[session_id]._abort_reason:
                    aborted_session = self.sessions.pop(session_id)
                if session_id in self.sessions:
                    self.sessions.move_to_end(session_id)
                    return self.sessions[session_id]

                event = self._creating.get(session_id)
                if event is None:
                    self._creating[session_id] = threading.Event()
                    self._creating_started[session_id] = time.monotonic()
                    create_session = True
                else:
                    create_session = False

            self._close_session(aborted_session)
            if create_session:
                break

            event.wait(timeout=180)

        try:
            with self._creation_slots:
                session = RSSGuardedSession(session_id, timeout=self.kernel_timeout, memory_limit_mb=self.kernel_memory_limit_mb)
            with self._lock:
                evicted_session = self._evict_lru_locked()
                self.sessions[session_id] = session
            self._close_session(evicted_session)
            return session
        finally:
            with self._lock:
                event = self._creating.pop(session_id, None)
                self._creating_started.pop(session_id, None)
            if event is not None:
                event.set()

    def _execute_sync(self, session_id: str, code: str, timeout: Optional[float]) -> dict:
        session = self._get_or_create_sync(session_id)
        return session.execute(code, timeout=timeout)

    async def execute(self, session_id: str, code: str, timeout: Optional[float]) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._execute_sync, session_id, code, timeout)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            session = self.sessions.pop(session_id, None)
        if session is not None:
            try:
                session.close()
            except Exception as e:
                logger.warning(f"Error closing session {session_id}: {e}")

    def stats(self) -> dict:
        with self._lock:
            now = time.monotonic()
            oldest_creation_seconds = max(
                (now - started for started in self._creating_started.values()), default=0.0
            )
            return {
                "kernel_rss_limit_mb": self.kernel_rss_limit_bytes // 1024**2,
                "kernel_rss_check_interval": self.kernel_rss_check_interval,
                "active_sessions": len(self.sessions),
                "max_sessions": self.max_sessions,
                "creating": len(self._creating),
                "creation_workers": self.creation_workers,
                "oldest_creation_seconds": round(oldest_creation_seconds, 1),
                "creation_stalled": oldest_creation_seconds > self.creation_stall_timeout,
            }


def create_app(pool: KernelPool) -> FastAPI:
    app = FastAPI(title="Local Kernel Pool Server")

    @app.post("/run_jupyter")
    async def run_jupyter(req: RunJupyterRequest):
        start = time.time()
        result = await pool.execute(req.session_id, req.code, req.timeout)
        execution_time = time.time() - start
        return {
            "status": "success" if result.get("success") else "error",
            "execution_time": execution_time,
            "output": {
                "result": "",
                "stdout": result.get("stdout", ""),
                "stderr": result.get("stderr", ""),
                "images": result.get("images", []),
            },
        }

    @app.post("/clear_session")
    async def clear_session(req: ClearSessionRequest):
        # Run off the event loop, since closing may wait for running code
        await asyncio.to_thread(pool.clear_session, req.session_id)
        return {"status": "ok"}

    @app.get("/health")
    async def health():
        stats = pool.stats()
        return {"status": "degraded" if stats["creation_stalled"] else "healthy", **stats}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=28950)
    parser.add_argument("--workers", type=int, default=32, help="Concurrent kernel creations/executions in flight.")
    parser.add_argument("--creation_workers", type=int, default=4, help="Maximum concurrent kernel subprocess startups.")
    parser.add_argument("--creation_stall_timeout", type=float, default=120.0, help="Seconds before pending kernel creation reports degraded health.")
    parser.add_argument("--max_sessions", type=int, default=48, help="Max live kernels held at once (LRU-evicted).")
    parser.add_argument("--kernel_timeout", type=float, default=200.0, help="Default per-execute timeout.")
    parser.add_argument(
        "--kernel_memory_limit_mb",
        type=int,
        default=0,
        help="Per-kernel virtual memory cap in MB (via `ulimit -v`), so a single runaway "
        "kernel can't exhaust the training node's RAM. Pass 0 to disable.",
    )
    parser.add_argument("--kernel_rss_limit_mb", type=int, default=10240, help="Kernel plus descendants RSS cap in MiB; 0 disables.")
    parser.add_argument("--kernel_rss_check_interval", type=float, default=0.5)
    parser.add_argument("--log_level", default="info")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    kernel_memory_limit_mb = args.kernel_memory_limit_mb if args.kernel_memory_limit_mb > 0 else None
    pool = KernelPool(
        max_sessions=args.max_sessions,
        num_workers=args.workers,
        kernel_timeout=args.kernel_timeout,
        kernel_memory_limit_mb=kernel_memory_limit_mb,
        creation_workers=args.creation_workers,
        creation_stall_timeout=args.creation_stall_timeout,
        kernel_rss_limit_mb=args.kernel_rss_limit_mb,
        kernel_rss_check_interval=args.kernel_rss_check_interval,
    )
    app = create_app(pool)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, access_log=False)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
