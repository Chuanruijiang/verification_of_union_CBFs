"""Persistent incident events and independent Python hang traces."""

import faulthandler
import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone
from pathlib import Path
import time


class SessionDiagnostics:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = folder / f"session-{stamp}.log"
        self.handler = RotatingFileHandler(
            self.path, maxBytes=5_000_000, backupCount=2
        )
        self.handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(threadName)s %(levelname)s %(name)s: %(message)s"
            )
        )
        root = logging.getLogger()
        if not root.handlers:
            root.addHandler(logging.StreamHandler())
        root.addHandler(self.handler)
        root.setLevel(logging.INFO)
        self.trace = open(folder / f"hang-{stamp}.log", "a", buffering=1)
        faulthandler.enable(file=self.trace, all_threads=True)
        self.next_heartbeat = 0
        self.last_state = 0
        self.event(
            "session_start",
            log=str(self.path),
            time_basis="UTC filename; system local log timestamps",
        )

    def event(self, name, **fields):
        logging.getLogger("mocap.session").info(
            "%s %s", name, json.dumps(fields, default=str, allow_nan=True)
        )

    def heartbeat(self):
        now = time.monotonic()
        if now >= self.next_heartbeat:
            self.next_heartbeat = now + 1
            faulthandler.dump_traceback_later(5, repeat=True, file=self.trace)

    def close(self):
        faulthandler.cancel_dump_traceback_later()
        self.event("session_end")
        self.handler.flush()
