"""Jupyter session that is killed when its memory (RSS) exceeds a limit."""
import logging
import threading

import psutil

from verl.tools.utils.local_jupyter_session import LocalJupyterSession

logger = logging.getLogger(__name__)


class RSSGuardedSession(LocalJupyterSession):
    def __init__(self, session_id, **kwargs):
        self.session_id = session_id
        self._execution_lock = threading.RLock()
        self._guard_lock = threading.RLock()
        self._abort_reason = None
        self._closed = False
        self._last_code = ""
        self._process = None
        super().__init__(**kwargs)
        self._process = psutil.Process(self._km.provisioner.pid)

    def check_rss(self, limit_bytes):
        with self._guard_lock:
            if self._closed or self._abort_reason or self._process is None:
                return
            try:
                processes = [self._process] + self._process.children(recursive=True)
                rss = 0
                for process in processes:
                    try:
                        rss += process.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                if rss <= limit_bytes:
                    return
                self._abort_reason = (
                    f"Memory limit exceeded: kernel and child RSS {rss / 2**30:.2f} GiB "
                    f"exceeded {limit_bytes / 2**30:.2f} GiB. Kernel terminated; "
                    "previous variables are lost. Use smaller images or arrays and retry."
                )
                logger.error("Kernel RSS limit: session=%s pid=%s rss_bytes=%s limit_bytes=%s code=%r",
                             self.session_id, self._process.pid, rss, limit_bytes, self._last_code)
                # Suspend the parent first so it cannot spawn more processes
                try:
                    self._process.suspend()
                    processes = [self._process] + self._process.children(recursive=True)
                except psutil.NoSuchProcess:
                    pass
                for process in reversed(processes):
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                return

    def execute(self, code, *, timeout=None):
        with self._execution_lock:
            with self._guard_lock:
                self._last_code = code
                unavailable = self._abort_reason or ("Kernel session closed; retry." if self._closed else None)
            if unavailable:
                return dict(success=False, stdout="", stderr=unavailable, images=[])
            result = super().execute(code, timeout=timeout)
            with self._guard_lock:
                if self._abort_reason:
                    return dict(success=False, stdout="", stderr=self._abort_reason, images=[])
            return result

    def close(self):
        with self._execution_lock, self._guard_lock:
            if not self._closed:
                self._closed = True
                super().close()
