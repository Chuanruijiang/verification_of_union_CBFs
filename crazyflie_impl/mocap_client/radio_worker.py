"""Latest-position transport; radio backpressure never blocks the Qt caller."""

from collections import deque
from queue import SimpleQueue
from threading import Condition, Thread
import logging
import time

logger = logging.getLogger(__name__)


class InlineRadio:
    """Synchronous transport for isolated tests with a simulated radio."""

    def __init__(self, cf):
        self.cf = cf

    def position(self, position):
        self.cf.extpos.send_extpos(*position)

    def action(self, label, callback, priority=False):
        callback()

    def velocity(self, callback):
        callback()

    def clear_velocity(self):
        pass

    def clear_positions(self):
        pass

    def errors(self):
        return ()

    def snapshot(self):
        return {}

    def close(self):
        pass


class RadioWorker:
    def __init__(self, cf):
        self.cf = cf
        self._condition = Condition()
        self._actions = deque()
        self._position = None
        self._velocity = None
        self._prefer_velocity = False
        self._closed = False
        self._errors = SimpleQueue()
        self.busy_since = None
        self.busy_label = None
        self.sent_positions = 0
        self.sent_velocities = 0
        self.last_success = None
        self._thread = Thread(target=self._run, name="MocapRadioWorker", daemon=True)
        self._thread.start()

    def position(self, position):
        with self._condition:
            if self._closed:
                raise RuntimeError("Radio worker is closed")
            self._position = (
                time.monotonic(),
                tuple(position),
                getattr(self.cf, "link", None),
            )
            self._condition.notify()

    def action(self, label, callback, priority=False):
        with self._condition:
            if self._closed:
                raise RuntimeError("Radio worker is closed")
            if priority:
                self._velocity = None
                self._actions.clear()
                self._position = None
            elif len(self._actions) >= 16:
                raise RuntimeError("Radio command queue is full")
            item = (
                label,
                callback,
                None if priority else time.monotonic() + 0.3,
                getattr(self.cf, "link", None),
            )
            (
                self._actions.appendleft(item)
                if priority
                else self._actions.append(item)
            )
            self._condition.notify()

    def velocity(self, callback):
        """Keep only the newest setpoint, sharing bandwidth with external XYZ."""
        with self._condition:
            if self._closed:
                raise RuntimeError("Radio worker is closed")
            self._velocity = (
                time.monotonic() + 0.15,
                callback,
                getattr(self.cf, "link", None),
            )
            self._condition.notify()

    def clear_velocity(self):
        with self._condition:
            self._velocity = None

    def clear_positions(self):
        with self._condition:
            self._position = None

    def errors(self):
        errors = []
        while not self._errors.empty():
            errors.append(self._errors.get_nowait())
        return errors

    def snapshot(self):
        with self._condition:
            return {
                "radio_task": self.busy_label,
                "radio_busy_s": (
                    None
                    if self.busy_since is None
                    else time.monotonic() - self.busy_since
                ),
                "radio_pending_actions": len(self._actions),
                "radio_sent_positions": self.sent_positions,
                "radio_sent_velocities": self.sent_velocities,
                "radio_last_success": self.last_success,
            }

    def close(self):
        with self._condition:
            self._closed = True
            self._velocity = None
            self._actions = deque(item for item in self._actions if item[2] is None)
            self._position = None
            self._condition.notify()
        # A driver may be stuck; closing the panel must not join it indefinitely.
        self._thread.join(timeout=0.05)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed
                    or self._actions
                    or self._position is not None
                    or self._velocity is not None
                )
                if self._closed and not self._actions:
                    return
                is_velocity = False
                if self._actions:
                    label, callback, deadline, link = self._actions.popleft()
                    is_position = False
                elif self._velocity is not None and (
                    self._position is None or self._prefer_velocity
                ):
                    deadline, callback, link = self._velocity
                    self._velocity = None
                    label = "world velocity"
                    is_position, is_velocity = False, True
                    self._prefer_velocity = False
                else:
                    timestamp, position, link = self._position
                    self._position = None
                    label, deadline = "external XYZ", timestamp + 0.2
                    callback = lambda: self.cf.extpos.send_extpos(*position)
                    is_position = True
                    self._prefer_velocity = True
                self.busy_since, self.busy_label = time.monotonic(), label
            try:
                if (
                    not self.cf.is_connected()
                    or getattr(self.cf, "link", None) is not link
                    or (hasattr(self.cf, "link") and link is None)
                ):
                    raise RuntimeError(
                        "Radio connection changed before transmission"
                    )
                if deadline is not None and time.monotonic() > deadline:
                    if is_position:
                        continue  # Never replay old measurements.
                    raise RuntimeError(
                        "Queued flight command expired; it was not sent"
                    )
                callback()
                self.last_success = time.monotonic()
                if is_position:
                    self.sent_positions += 1
                if is_velocity:
                    self.sent_velocities += 1
            except Exception as error:
                message = f"{label}: {error}"
                logger.exception("Mocap radio operation failed: %s", label)
                self._errors.put(message)
            finally:
                with self._condition:
                    self.busy_since = self.busy_label = None
