import math
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from mocap_client.marker_tracking import MarkerTracker, TrackingError, z_up


class TrackerTests(unittest.TestCase):
    def test_y_up_conversion_and_origin(self):
        self.assertEqual(z_up((4, 5, 6), (1, 2, 3)), (3, -3, 3))

    def test_reordered_markers_keep_same_target(self):
        tracker = MarkerTracker()
        tracker.capture((1, 1, [(0, 0, 0), (1, 1, 1)]), 1, 1)
        result = tracker.update((1.02, 2, [(1.01, 1.02, 1), (0, 0, 0)]), 1.02)
        for actual, expected in zip(result, (0.01, 0, 0.02)):
            self.assertAlmostEqual(actual, expected)

    def test_ambiguous_selection_rejected(self):
        with self.assertRaises(TrackingError):
            MarkerTracker().capture((1, 1, [(0, 0, 0), (0.01, 0, 0)]), 0, 1)

    def test_ambiguity_latches_tracking_off(self):
        tracker = MarkerTracker()
        tracker.capture((1, 1, [(0, 0, 0)]), 0, 1)
        with self.assertRaises(TrackingError):
            tracker.update((1.02, 2, [(0.01, 0, 0), (-0.01, 0, 0)]), 1.02)
        self.assertIsNone(tracker.origin)
        self.assertEqual(tracker.last_failure["marker_count"], 2)
        self.assertIn("Ambiguous", tracker.last_failure["reason"])
        self.assertIsNone(tracker.update((1.04, 3, [(0, 0, 0)]), 1.04))

    def test_stale_missing_and_jumps_stop_tracking(self):
        for sample, now in [
            ((1, 1, [(0, 0, 0)]), 1.3),
            ((1.02, 2, []), 1.02),
            ((1.02, 2, [(1, 0, 0)]), 1.02),
            ((1.02, 2, [(math.nan, 0, 0)]), 1.02),
        ]:
            with self.subTest(sample=sample):
                tracker = MarkerTracker()
                tracker.capture((1, 1, [(0, 0, 0)]), 0, 1)
                with self.assertRaises(TrackingError):
                    tracker.update(sample, now)
                self.assertIsNone(tracker.origin)

    def test_duplicates_not_forwarded(self):
        tracker = MarkerTracker()
        sample = (1, 1, [(0, 0, 0)])
        tracker.capture(sample, 0, 1)
        self.assertIsNone(tracker.update(sample, 1.02))

    def test_buffered_continuity_survives_half_second_ui_pause(self):
        tracker = MarkerTracker()
        tracker.capture((1, 1, [(0, 0, 0)]), 0, 1)
        samples = tuple(
            (1 + i * 0.01, i + 1, [(i * 0.001, 0, 0)]) for i in range(1, 51)
        )
        position = tracker.update_batch(samples, 1.5)
        self.assertAlmostEqual(position[0], 0.05)

    def test_buffer_does_not_hide_real_source_gap_or_stale_data(self):
        for samples, now in [
            (((1.3, 2, [(0, 0, 0)]),), 1.3),
            (((1.01, 2, [(0, 0, 0)]),), 1.5),
        ]:
            tracker = MarkerTracker()
            tracker.capture((1, 1, [(0, 0, 0)]), 0, 1)
            with self.assertRaises(TrackingError):
                tracker.update_batch(samples, now)
            self.assertIsNone(tracker.origin)


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from mocap_client.mocap_panel import MocapPanel

        class Param:
            is_updated = True

            def __init__(self):
                self.values = {
                    "stabilizer": {"estimator": "1"},
                    "kalman": {
                        key: "0"
                        for key in (
                            "initialX",
                            "initialY",
                            "initialZ",
                            "initialYaw",
                            "resetEstimation",
                        )
                    },
                }
                self.writes = []

            def set_value(self, name, value):
                group, key = name.split(".")
                self.values[group][key] = value
                self.writes.append((name, value))

            def request_param_update(self, name):
                pass

        self.positions = []
        self.cf = SimpleNamespace(
            is_connected=lambda: True,
            param=Param(),
            extpos=SimpleNamespace(send_extpos=lambda *p: self.positions.append(p)),
        )
        from mocap_client.radio_worker import InlineRadio

        self.panel = MocapPanel(self.cf, radio=InlineRadio(self.cf))
        self.panel.timer.stop()
        self.client = SimpleNamespace(
            marker_sample=None, data_thread=SimpleNamespace(is_alive=lambda: True)
        )
        self.panel.client = self.client

    def tearDown(self):
        self.panel.client = None
        self.panel.shutdown()
        self.panel.deleteLater()

    def sample(self, point, frame):
        self.client.marker_sample = (time.monotonic(), frame, [point])

    def test_remembers_network_settings_and_marker_index_across_launches(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from PyQt6.QtCore import QSettings
        from mocap_client.mocap_panel import MocapPanel
        from mocap_client.radio_worker import InlineRadio

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "mocap.ini")
            panel = MocapPanel(
                self.cf,
                radio=InlineRadio(self.cf),
                settings=QSettings(path, QSettings.Format.IniFormat),
            )
            panel.server.setText("192.0.2.1")
            panel.local.setText("192.0.2.2")
            panel.cast_type.setCurrentText("Unicast")
            panel.index.setValue(7)
            panel.allow_flight.setChecked(True)
            panel.saved_origin = (1, 2, 3)
            panel.shutdown()

            restored = MocapPanel(
                self.cf,
                radio=InlineRadio(self.cf),
                settings=QSettings(path, QSettings.Format.IniFormat),
            )
            try:
                self.assertEqual(restored.server.text(), "192.0.2.1")
                self.assertEqual(restored.local.text(), "192.0.2.2")
                self.assertEqual(restored.cast_type.currentText(), "Unicast")
                self.assertEqual(restored.index.value(), 7)
                self.assertIsNone(restored.client)
                self.assertIsNone(restored.saved_origin)
                self.assertFalse(restored.allow_flight.isChecked())
            finally:
                restored.shutdown()

    def test_set_origin_requires_a_fresh_valid_marker(self):
        self.panel.feed_button.click()
        self.assertIn("No fresh mocap frame", self.panel.status.text())
        self.sample((1, 2, 3), 1)
        self.panel.index.setValue(1)
        self.panel.feed_button.click()
        self.assertIn("Select a valid marker index", self.panel.status.text())
        self.assertIsNone(self.panel.saved_origin)
        self.assertFalse(self.panel.initializing)
        self.assertFalse(self.panel.feeding)
        self.assertFalse(self.cf.param.writes)
        self.assertFalse(self.positions)

    def test_gui_tick_returns_while_radio_send_is_blocked(self):
        from threading import Event
        from mocap_client.radio_worker import RadioWorker

        entered, release = Event(), Event()

        def blocked_send(*position):
            entered.set()
            release.wait(1)

        self.cf.extpos.send_extpos = blocked_send
        self.panel.radio = RadioWorker(self.cf)
        self.sample((0, 0, 0), 1)
        self.panel.tracker.capture(self.client.marker_sample, 0, time.monotonic())
        self.panel.feeding = True
        try:
            self.sample((0.001, 0, 0), 2)
            self.panel.tick()
            self.assertTrue(entered.wait(0.5))
            self.sample((0.002, 0, 0), 3)
            start = time.monotonic()
            self.panel.tick()
            self.assertLess(time.monotonic() - start, 0.2)
            self.assertTrue(self.panel.feeding)
        finally:
            release.set()

    def test_buffered_tracking_sends_only_latest_position(self):
        self.panel.tracker.capture((99.95, 1, [(0, 0, 0)]), 0, 99.95)
        samples = tuple(
            (99.95 + i * 0.01, i + 1, [(i * 0.001, 0, 0)]) for i in range(1, 6)
        )
        self.client.marker_sample = samples[-1]
        self.client.marker_samples_after = lambda timestamp: samples
        self.panel.feeding = True
        self.panel.update_diagnostics = lambda *args: None
        with patch("mocap_client.mocap_panel.time.monotonic", return_value=100):
            self.panel.tick()
        self.assertTrue(self.panel.feeding)
        self.assertEqual(len(self.positions), 1)
        self.assertAlmostEqual(self.positions[0][0], 0.005)

    def test_resume_after_ground_tracking_loss_preserves_origin_and_estimator(self):
        self.panel.saved_origin = (1, 2, 3)
        self.cf.param.values["stabilizer"]["estimator"] = "2"
        self.sample((1.01, 2.02, 3), 2)
        self.panel.resume_feed()
        self.assertTrue(self.panel.feeding)
        self.assertEqual(self.panel.tracker.origin, (1, 2, 3))
        self.assertFalse(self.cf.param.writes)
        self.assertAlmostEqual(self.positions[-1][2], 0.02)

    def test_resume_rejects_different_resting_location(self):
        self.panel.saved_origin = (1, 2, 3)
        self.cf.param.values["stabilizer"]["estimator"] = "2"
        self.sample((2, 2, 3), 2)
        self.panel.resume_feed()
        self.assertFalse(self.panel.feeding)
        self.assertFalse(self.positions)
        self.assertEqual(self.panel.saved_origin, (1, 2, 3))

    def test_background_frame_during_diagnostics_does_not_stop_feed(self):
        clock = [100.0]
        self.client.marker_sample = (99.99, 1, [(0, 0, 0)])
        self.panel.tracker.capture(self.client.marker_sample, 0, 100)
        self.panel.feeding = True

        def diagnostic_work(now, connected):
            clock[0] = 100.01
            self.client.marker_sample = (100.01, 2, [(0.001, 0, 0)])

        self.panel.update_diagnostics = diagnostic_work
        with patch(
            "mocap_client.mocap_panel.time.monotonic", side_effect=lambda: clock[0]
        ):
            self.panel.tick()
        self.assertTrue(self.panel.feeding)
        self.assertIsNotNone(self.panel.tracker.origin)
        self.assertEqual(len(self.positions), 1)

    def test_flight_readiness_exception_does_not_stop_position_feed(self):
        self.sample((0, 0, 0), 1)
        self.panel.tracker.capture(self.client.marker_sample, 0, time.monotonic())
        self.panel.feeding = True
        from unittest.mock import Mock

        self.panel.flight = Mock(active=False)
        self.panel.flight.refresh.side_effect = RuntimeError(
            "readiness check failed"
        )
        self.sample((0.001, 0, 0), 2)
        with self.assertLogs("mocap_client.mocap_panel", level="ERROR"):
            self.panel.tick()
        self.assertTrue(self.panel.feeding)
        self.assertIsNotNone(self.panel.tracker.origin)
        self.assertEqual(len(self.positions), 1)
        self.panel.flight = None

    def test_diagnostics_identify_complementary_estimator(self):
        self.panel.tick()
        self.assertIn("Complementary", self.panel.estimator_status.text())

    def test_diagnostics_show_drone_received_and_estimated_coordinates(self):
        self.panel.diagnostic_sample = (
            time.monotonic(),
            {
                "ext_pos.X": 1,
                "ext_pos.Y": 2,
                "ext_pos.Z": 3,
                "stateEstimate.x": 0,
                "stateEstimate.y": 0,
                "stateEstimate.z": 35,
            },
        )
        self.panel.tick()
        self.assertIn("1.000, 2.000, 3.000", self.panel.uplink_status.text())
        self.assertIn("0.000, 0.000, 35.000", self.panel.estimate_status.text())

    def test_timeout_reports_estimator_and_does_not_claim_active(self):
        self.sample((1, 2, 3), 1)
        self.panel.feed_button.click()
        self.cf.param.values["stabilizer"]["estimator"] = "1"
        self.panel.init_deadline = time.monotonic() - 1
        self.panel.tick()
        self.assertFalse(self.panel.feeding)
        self.assertIn("reported estimator=1", self.panel.status.text())

    def test_one_click_sets_origin_and_starts_xyz_feed(self):
        from PyQt6.QtTest import QTest

        self.sample((1, 2, 3), 1)
        self.panel.allow_flight.setChecked(True)
        self.panel.feed_button.click()
        self.assertEqual(self.panel.tracker.origin, (1, 2, 3))
        self.assertIsNone(self.panel.saved_origin)
        self.assertTrue(self.panel.initializing)
        self.assertFalse(self.panel.allow_flight.isChecked())
        self.assertEqual(self.panel.feed_button.text(), "Stop XYZ Feed")
        self.sample((1.01, 2, 3), 2)
        self.panel.tick()
        self.assertEqual(self.cf.param.values["kalman"]["resetEstimation"], "1")
        QTest.qWait(175)
        self.assertTrue(self.panel.feeding)
        self.assertEqual(self.panel.saved_origin, (1, 2, 3))
        self.assertEqual(self.cf.param.values["kalman"]["resetEstimation"], "0")
        self.sample((1.02, 2.01, 3), 3)
        self.panel.tick()
        self.assertGreaterEqual(len(self.positions), 2)
        self.assertAlmostEqual(self.positions[-1][2], 0.01)
        sent = len(self.positions)
        self.client.marker_sample = (time.monotonic() - 0.3, 4, [(1.02, 2.01, 3)])
        self.panel.tick()
        self.assertFalse(self.panel.feeding)
        self.assertEqual(len(self.positions), sent)

    def test_stop_button_cancels_pending_origin_initialization(self):
        label = self.panel.feed_button.text()
        self.sample((1, 2, 3), 1)
        self.panel.feed_button.click()
        self.sample((1, 2, 3), 2)
        with patch("mocap_client.mocap_panel.QTimer.singleShot") as schedule:
            self.panel.tick()
        self.assertEqual(self.cf.param.values["kalman"]["resetEstimation"], "1")

        self.panel.feed_button.click()
        schedule.call_args.args[1]()

        self.assertFalse(self.panel.initializing)
        self.assertFalse(self.panel.feeding)
        self.assertIsNone(self.panel.saved_origin)
        self.assertEqual(self.cf.param.values["kalman"]["resetEstimation"], "0")
        self.assertEqual(self.panel.feed_button.text(), label)


if __name__ == "__main__":
    unittest.main()
