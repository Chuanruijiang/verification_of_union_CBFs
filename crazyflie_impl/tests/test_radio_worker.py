import time
import unittest
from threading import Event
from types import SimpleNamespace

from mocap_client.radio_worker import RadioWorker


class RadioWorkerTests(unittest.TestCase):
    def setUp(self):
        self.entered = Event()
        self.release = Event()
        self.finished = Event()
        self.calls = []

        def send(*position):
            self.calls.append(position)
            if len(self.calls) == 1:
                self.entered.set()
                self.release.wait(2)
            else:
                self.finished.set()

        self.cf = SimpleNamespace(
            is_connected=lambda: True,
            link=object(),
            extpos=SimpleNamespace(send_extpos=send),
        )
        self.worker = RadioWorker(self.cf)

    def tearDown(self):
        self.release.set()
        self.worker.close()
        self.worker._thread.join(timeout=0.5)

    def block_radio(self):
        self.worker.position((0, 0, 0))
        self.assertTrue(self.entered.wait(0.5))

    def test_blocked_radio_keeps_only_newest_position(self):
        self.block_radio()
        for index in range(1, 100):
            self.worker.position((index, 0, 0))
        self.release.set()
        self.assertTrue(self.finished.wait(0.5))
        self.assertEqual(self.calls, [(0, 0, 0), (99, 0, 0)])

    def test_stop_preempts_pending_commands_and_survives_close(self):
        self.block_radio()
        commands = []
        stopped = Event()
        self.worker.action("takeoff", lambda: commands.append("takeoff"))
        self.worker.action(
            "motor stop",
            lambda: (commands.append("stop"), stopped.set()),
            priority=True,
        )
        self.worker.close()
        self.assertTrue(self.worker._thread.is_alive())
        self.release.set()
        self.assertTrue(stopped.wait(0.5))
        self.assertEqual(commands, ["stop"])

    def test_velocity_coalesces_without_starving_position(self):
        self.block_radio()
        sent = []
        velocity_sent = Event()
        for index in range(100):
            self.worker.velocity(
                lambda i=index: (sent.append(i), velocity_sent.set())
            )
        self.worker.position((9, 0, 0))
        self.release.set()
        self.assertTrue(velocity_sent.wait(0.5))
        self.assertTrue(self.finished.wait(0.5))
        self.assertEqual(sent, [99])
        self.assertEqual(self.calls[-1], (9, 0, 0))

    def test_priority_stop_discards_pending_velocity(self):
        self.block_radio()
        sent = []
        stopped = Event()
        self.worker.velocity(lambda: sent.append("velocity"))
        self.worker.action("stop", stopped.set, priority=True)
        self.release.set()
        self.assertTrue(stopped.wait(0.5))
        self.assertFalse(sent)

    def test_close_does_not_wait_for_blocked_driver(self):
        self.block_radio()
        start = time.monotonic()
        self.worker.close()
        self.assertLess(time.monotonic() - start, 0.4)
        self.assertTrue(self.worker._thread.is_alive())

    def test_stale_flight_command_is_not_replayed(self):
        self.block_radio()
        commands = []
        self.worker.action("takeoff", lambda: commands.append("takeoff"))
        self.release.wait(0.35)
        with self.assertLogs("mocap_client.radio_worker", level="ERROR"):
            self.release.set()
            self.worker._thread.join(
                timeout=0.05
            )  # Worker stays alive awaiting further tasks.
            deadline = time.monotonic() + 0.5
            errors = []
            while not errors and time.monotonic() < deadline:
                errors = self.worker.errors()
                time.sleep(0.001)
        self.assertFalse(commands)
        self.assertTrue(any("expired" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
