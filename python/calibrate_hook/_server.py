"""Non-blocking Unix-socket publisher used by the hook.

Design constraints: never block the training thread, never raise into it,
never leak a socket file, and behave under ``fork`` (DataLoader workers).
"""

from __future__ import annotations

import atexit
import collections
import json
import os
import select
import socket
import threading
from typing import Any, Deque, Dict, List, Optional

_BACKLOG = 64  # recent events replayed to a newly connected watcher
# Unsent bytes a watcher may fall behind by before it is dropped. Socket
# buffers are small (8 KiB on macOS), so a short queue is normal.
_MAX_PENDING = 1 << 20


class _Client:
    """A watcher and the bytes its socket has not accepted yet."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.pending = bytearray()

    def send(self, data: bytes = b"") -> bool:
        """Queue ``data`` and write what fits. Never blocks; False = drop."""
        self.pending += data
        try:
            while self.pending:
                del self.pending[: self.sock.send(self.pending)]
        except (BlockingIOError, InterruptedError):
            pass
        except Exception:
            self.close()
            return False
        if len(self.pending) > _MAX_PENDING:
            self.close()
            return False
        return True

    def finish(self) -> None:
        """Give the last events a moment to leave before closing."""
        try:
            if self.pending:
                self.sock.settimeout(0.5)
                self.sock.sendall(bytes(self.pending))
        except Exception:
            pass
        self.close()

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def socket_path(pid: Optional[int] = None, hook_dir: Optional[str] = None) -> str:
    """Where the hook of process ``pid`` (default: this one) listens."""
    d = hook_dir or os.environ.get("CALIBRATE_HOOK_DIR") or "/tmp"
    return os.path.join(d, f"calibrate-hook-{pid or os.getpid()}.sock")


class HookServer:
    """Publishes messages to every connected watcher, starting with ``hello``."""

    def __init__(self, hello: Dict[str, Any], hook_dir: Optional[str] = None) -> None:
        self._hello = (json.dumps(hello) + "\n").encode()
        self._backlog: Deque[bytes] = collections.deque(maxlen=_BACKLOG)
        self._clients: List[_Client] = []
        self._lock = threading.Lock()
        self._owner_pid = os.getpid()
        self._closed = False
        self.path: Optional[str] = None
        self._sock: Optional[socket.socket] = None
        if not hasattr(socket, "AF_UNIX"):
            return
        try:
            path = socket_path(hook_dir=hook_dir)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old = os.umask(0o177)  # socket file mode 0600: owner (and root) only
            try:
                s.bind(path)
            except OSError:
                s.close()
                raise
            finally:
                os.umask(old)
            s.listen(8)
            s.setblocking(False)
            self._sock = s
            self.path = path
            atexit.register(self.close)
            threading.Thread(target=self._accept_loop, name="calibrate-hook", daemon=True).start()
        except Exception:
            self._sock = None
            self.path = None

    def _accept_loop(self) -> None:
        while not self._closed and self._sock is not None:
            try:
                with self._lock:
                    behind = [c.sock for c in self._clients if c.pending]
                r, w, _ = select.select([self._sock], behind, [], 0.05 if behind else 0.2)
                if w:
                    with self._lock:
                        self._clients = [c for c in self._clients if not c.pending or c.send()]
                if not r:
                    continue
                conn, _ = self._sock.accept()
                conn.setblocking(False)
                client = _Client(conn)
                with self._lock:
                    if client.send(self._hello + b"".join(self._backlog)):
                        self._clients.append(client)
            except Exception:
                if self._closed:
                    return

    def publish(self, msg: Dict[str, Any]) -> None:
        if self._closed or os.getpid() != self._owner_pid:
            return
        try:
            line = (json.dumps(msg) + "\n").encode()
        except Exception:
            return
        with self._lock:
            self._backlog.append(line)
            self._clients = [c for c in self._clients if c.send(line)]

    def close(self) -> None:
        # Forked children inherit atexit handlers; only the creator cleans up.
        if self._closed or os.getpid() != self._owner_pid:
            return
        self._closed = True
        with self._lock:
            for c in self._clients:
                c.finish()
            self._clients = []
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        if self.path:
            try:
                os.unlink(self.path)
            except OSError:
                pass
