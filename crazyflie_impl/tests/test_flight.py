import time
import unittest
import threading
from unittest.mock import patch
from types import SimpleNamespace

from mocap_client.flight_control import MocapFlight
from mocap_client.marker_tracking import MarkerTracker


class Widget:
    def __init__(self, value=False):
        self.value, self.text = value, ""

    def isChecked(self):
        return self.value

    def setChecked(self, value):
        self.value = value

    def setEnabled(self, value):
        self.value = value

    def isEnabled(self):
        return self.value

    def setToolTip(self, text):
        self.text = text

    def toolTip(self):
        return self.text

    def setText(self, text):
        self.text = text


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.sample = (time.monotonic(), 1, [(0, 0, 0)])
        tracker = MarkerTracker()
        tracker.capture(self.sample, 0, time.monotonic())
        self.connected = True
        self.pad = False
        cf = SimpleNamespace(
            is_connected=lambda: self.connected,
            param=SimpleNamespace(
                is_updated=True,
                values={"stabilizer": {"estimator": "2"}},
                set_value=lambda *a: self.calls.append(("param", a)),
            ),
            high_level_commander=SimpleNamespace(
                takeoff=lambda *a, **kw: self.calls.append(("takeoff", a, kw)),
                land=lambda *a, **kw: self.calls.append(("land", a, kw)),
                stop=lambda: self.calls.append(("stop",)),
            ),
        )
        self.panel = SimpleNamespace(
            cf=cf,
            allow_flight=Widget(True),
            feeding=True,
            tracker=tracker,
            sample=lambda: self.sample,
            diagnostic_sample=(
                time.monotonic(),
                {
                    **{f"ext_pos.{a}": 0.0 for a in "XYZ"},
                    **{f"stateEstimate.{a}": 0.0 for a in "xyz"},
                },
            ),
            flight_status=Widget(),
            status=Widget(),
        )
        self.tab = SimpleNamespace(
            _flight_command=lambda a: self.calls.append(("other", a)),
            _can_fly_deprecated=1,
            commanderBox=Widget(),
            _helper=SimpleNamespace(
                pose_logger=SimpleNamespace(pose=(0, 0, 0, 0, 0, 0))
            ),
        )
        self.flight = MocapFlight(self.panel, self.tab, lambda: self.pad)

    def ready(self):
        self.flight.stable_since = time.monotonic() - 2
        self.flight.refresh()

    def test_readiness_alone_never_sends_commands(self):
        self.ready()
        self.assertTrue(self.tab.commanderBox.isEnabled())
        self.assertEqual(self.calls, [])

    def test_default_readiness_reuses_existing_reader_without_thread_growth(self):
        reader_calls = []
        self.tab._helper.inputDeviceReader = SimpleNamespace(
            available_devices=lambda: reader_calls.append(1) or []
        )
        with patch(
            "cfclient.utils.input.JoystickReader",
            side_effect=AssertionError("New reader created"),
        ):
            flight = MocapFlight(self.panel, self.tab)
            threads_before = {t.ident for t in threading.enumerate()}
            now = time.monotonic()
            with patch(
                "mocap_client.flight_control.time.monotonic", return_value=now
            ):
                for _ in range(20000):
                    flight.refresh()
            self.assertEqual(
                {t.ident for t in threading.enumerate()}, threads_before
            )
        self.assertEqual(len(reader_calls), 20000)
        self.assertFalse(self.calls)

    def test_reused_reader_still_blocks_gamepad_conflicts(self):
        self.tab._helper.inputDeviceReader = SimpleNamespace(
            available_devices=lambda: [object()]
        )
        flight = MocapFlight(self.panel, self.tab)
        flight.refresh()
        self.assertFalse(self.tab.commanderBox.isEnabled())
        self.assertIn("Xbox", self.tab.commanderBox.toolTip())

    def test_frame_arriving_during_readiness_is_not_stale(self):
        clock = [100.0]

        def arriving_frame():
            clock[0] = 100.01
            return (100.01, 2, [(0, 0, 0)])

        self.panel.sample = arriving_frame
        self.panel.diagnostic_sample = (99.99, self.panel.diagnostic_sample[1])
        with patch(
            "mocap_client.flight_control.time.monotonic",
            side_effect=lambda: clock[0],
        ):
            self.assertIsNone(self.flight.reason(100.0))

    def test_joystick_and_firmware_checks_remain(self):
        self.pad = True
        self.ready()
        self.assertFalse(self.tab.commanderBox.isEnabled())
        self.pad = False
        self.tab._can_fly_deprecated = 0
        self.ready()
        self.assertFalse(self.tab.commanderBox.isEnabled())

    def test_mismatched_or_stale_positions_block(self):
        self.panel.diagnostic_sample[1]["stateEstimate.z"] = 34
        self.ready()
        self.assertFalse(self.tab.commanderBox.isEnabled())
        self.panel.diagnostic_sample = (
            time.monotonic() - 1,
            self.panel.diagnostic_sample[1],
        )
        self.ready()
        self.assertFalse(self.tab.commanderBox.isEnabled())

    def test_click_sends_bounded_takeoff_once(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertEqual(self.calls[-1], ("takeoff", (0.3, 2.0), {"yaw": 0.0}))
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertEqual(sum(c[0] == "takeoff" for c in self.calls), 1)

    def test_wrong_heading_blocks_takeoff(self):
        self.ready()
        self.tab._helper.pose_logger.pose = (0, 0, 0, 0, 0, 92)
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertFalse(self.calls)
        self.assertFalse(self.flight.active)
        self.assertTrue(self.panel.allow_flight.isChecked())
        self.assertTrue(self.panel.feeding)
        self.assertIn("yaw", self.panel.status.text)
        self.tab._helper.pose_logger.pose = (0, 0, 0, 0, 0, 0)
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertTrue(self.flight.active)

    def test_above_floor_rejection_preserves_permission_and_can_retry(self):
        self.panel.tracker.position = (0, 0.15, 0)
        data = self.panel.diagnostic_sample[1]
        data["ext_pos.Z"] = data["stateEstimate.z"] = 0.15
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertFalse(self.calls)
        self.assertFalse(self.flight.active)
        self.assertTrue(self.panel.allow_flight.isChecked())
        self.assertTrue(self.panel.feeding)
        self.assertIn("calibrated floor", self.panel.status.text)
        self.panel.tracker.position = (0, 0, 0)
        data["ext_pos.Z"] = data["stateEstimate.z"] = 0
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertTrue(self.flight.active)

    def test_repeated_landing_and_takeoff_away_from_xy_origin(self):
        for x, y in [(0, 0), (-1.5, -1.0), (1.0, 0.5)]:
            self.panel.tracker.position = (x, 0.03, -y)
            data = self.panel.diagnostic_sample[1]
            for axis, value in zip("XYZ", (x, y, 0.03)):
                data[f"ext_pos.{axis}"] = value
                data[f"stateEstimate.{axis.lower()}"] = value
            self.ready()
            self.flight.command(SimpleNamespace(name="TAKE_OFF"))
            self.assertTrue(self.flight.active)
            with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
                self.flight.command(SimpleNamespace(name="LAND"))
                timer.call_args.args[1]()
            self.assertFalse(self.flight.active)
            self.assertTrue(self.panel.allow_flight.isChecked())
            self.assertTrue(self.panel.feeding)
        self.assertEqual(sum(c[0] == "takeoff" for c in self.calls), 3)
        self.assertEqual(sum(c[0] == "land" for c in self.calls), 3)
        self.assertEqual(sum(c[0] == "stop" for c in self.calls), 3)

    def test_tracking_loss_sends_motor_stop(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.sample = (time.monotonic() - 1, 1, [(0, 0, 0)])
        self.flight.refresh()
        self.assertEqual(self.calls[-1], ("stop",))
        self.assertFalse(self.flight.active)
        self.assertFalse(self.panel.allow_flight.isChecked())

    def test_normal_landing_preserves_xyz_and_flight_permission(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            self.flight.command(SimpleNamespace(name="LAND"))
            self.assertTrue(self.flight.landing)
            complete = timer.call_args.args[1]
            complete()
        self.assertEqual(self.calls[-1], ("stop",))
        self.assertFalse(self.flight.active)
        self.assertFalse(self.flight.landing)
        self.assertTrue(self.panel.feeding)
        self.assertTrue(self.panel.allow_flight.isChecked())
        self.ready()
        self.assertTrue(self.tab.commanderBox.isEnabled())

    def test_landing_callback_cannot_run_after_abort(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            self.flight.command(SimpleNamespace(name="LAND"))
            complete = timer.call_args.args[1]
            self.flight.abort("Tracking lost")
            calls = len(self.calls)
            complete()
        self.assertEqual(len(self.calls), calls)
        self.assertFalse(self.panel.allow_flight.isChecked())

    def test_disconnection_does_not_claim_stop_delivered(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.connected = False
        self.flight.refresh()
        self.assertIn("stop command cannot be delivered", self.panel.status.text)
        self.assertNotEqual(self.calls[-1], ("stop",))


if __name__ == "__main__":
    unittest.main()
