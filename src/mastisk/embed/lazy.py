"""Load-on-demand, unload-when-idle wrapper for CPU models: memory is only spent while a model is in use."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

from mastisk.log import get_logger

log = get_logger("lazy")
T = TypeVar("T")


class LazyModel(Generic[T]):
    def __init__(self, name: str, loader: Callable[[], T], idle_unload_s: float = 600.0):
        self.name = name
        self._loader = loader
        self._idle = idle_unload_s
        self._obj: T | None = None
        self._last_used = 0.0
        self._lock = threading.Lock()
        self._failed: str | None = None

    @property
    def loaded(self) -> bool:
        return self._obj is not None

    @property
    def failed(self) -> str | None:
        return self._failed

    def get(self) -> T | None:
        with self._lock:
            if self._failed:
                return None
            if self._obj is None:
                t0 = time.perf_counter()
                try:
                    self._obj = self._loader()
                except Exception as e:  # noqa: BLE001
                    self._failed = f"{e.__class__.__name__}: {e}"
                    log.warning("%s unavailable: %s", self.name, self._failed)
                    return None
                log.info("loaded %s in %.1fs", self.name, time.perf_counter() - t0)
            self._last_used = time.monotonic()
            return self._obj

    def unload(self) -> bool:
        """Release the model now, regardless of how recently it was used."""
        with self._lock:
            if self._obj is None:
                return False
            self._obj = None
            log.info("unloaded %s", self.name)
            return True

    def maybe_unload(self) -> bool:
        with self._lock:
            if self._obj is not None and time.monotonic() - self._last_used > self._idle:
                self._obj = None
                log.info("unloaded idle %s", self.name)
                return True
        return False
