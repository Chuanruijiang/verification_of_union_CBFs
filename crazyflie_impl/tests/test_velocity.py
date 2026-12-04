import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mocap_client.velocity_setpoint_adapter import AdapterConfig, VelocityAdapter
from switching_cbf_qp.cbf_filters import (
    ComposedCBFFilter,
    BNCBFFilter,
    SwitchingCBFFilter,
)
from switching_cbf_qp.nominal_controllers import PGoalController, PIGoalController
from switching_cbf_qp.single_integrator_controller import (
    VxVyCommander,
    quantize_position,
)
from utils.velocity_projection import CBFDomainError, CBFInfeasibleError

if __package__:
    from . import test_flight as fixtures
else:
    import test_flight as fixtures


class ControllerTests(unittest.TestCase):
    def test_goal_direction_norm_limit_and_zero_at_goal(self):
        control = VxVyCommander(PGoalController(kp=0.4))
        self.assertEqual(control.command(0, 0), (0, 0.5))
        self.assertEqual(control.command(0, 5), (0, 0))
        vx, vy = control.command(2, -2)
        self.assertLess(vx, 0)
        self.assertGreater(vy, 0)
        self.assertAlmostEqual(math.hypot(vx, vy), 0.5)
        self.assertAlmostEqual(control.command(0, 4.9)[1], 0.04)

    def test_quantization_disabled_preserves_measurement(self):
        self.assertEqual(
            quantize_position(0.123456, -0.987654), (0.123456, -0.987654)
        )

    def test_quantization_positive_negative_and_error_bound(self):
        self.assertEqual(quantize_position(0.123, -0.127, 0.01), (0.12, -0.13))
        for resolution in (0.01, 0.1):
            for x in (-1.238, -0.024, 0, 0.036, 1.789):
                qx, qy = quantize_position(x, -x, resolution)
                self.assertLessEqual(abs(qx - x), resolution / 2 + 1e-12)
                self.assertLessEqual(abs(qy + x), resolution / 2 + 1e-12)

    def test_upper_controller_uses_quantized_position_and_logs_both(self):
        control = VxVyCommander(
            PGoalController(kp=0.4), goal=(0, 0), position_resolution=0.1
        )
        first = control.command(0.123, -0.127)
        second = control.command(0.139, -0.111)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first[0], -0.04)
        self.assertAlmostEqual(first[1], 0.04)
        self.assertEqual(control.last_raw_position, (0.139, -0.111))
        self.assertEqual(control.last_position, (0.1, -0.1))
        self.assertEqual(control.goal, (0, 0))
        # Turning quantization off restores measurement sensitivity.
        control.position_resolution = None
        self.assertNotEqual(control.command(0.139, -0.111), first)

    def test_invalid_quantization_settings_and_feedback_rejected(self):
        for resolution in (0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                VxVyCommander(position_resolution=resolution)
        with self.assertRaises(ValueError):
            quantize_position(float("nan"), 0, 0.01)

    def test_altitude_yaw_feedback_wrap_units_and_limits(self):
        adapter = VelocityAdapter()
        adapter.capture_hover(0.3, 179)
        self.assertEqual(adapter.command(0.1, 0, 0.3, 179), (0.1, 0, 0, 0))
        self.assertEqual(adapter.command(0, 0, 0, -179), (0, 0, 0.15, -2))
        self.assertEqual(adapter.command(0, 0, 1, 0), (0, 0, -0.15, 30))

    def test_invalid_commands_rejected_and_horizontal_velocity_passes_through(self):
        adapter = VelocityAdapter()
        with self.assertRaises(ValueError):
            adapter.command(0, 0, 0.3, 0)
        adapter.capture_hover(0.3, 0)
        # The commander owns speed limits. Adapter must not clip/reject XY.
        self.assertEqual(adapter.command(0.4, 0.4, 0.3, 0), (0.4, 0.4, 0, 0))
        self.assertFalse(hasattr(adapter.config, "max_horizontal_speed"))
        for args in ((float("nan"), 0, 0.3, 0), (0, 0, float("nan"), 0)):
            with self.assertRaises(ValueError):
                adapter.command(*args)
        with self.assertRaises(ValueError):
            PGoalController(kp=-1)
        with self.assertRaises(ValueError):
            VelocityAdapter(AdapterConfig(max_vertical_speed=float("nan")))


class VelocityFlightTests(unittest.TestCase):
    def setUp(self):
        fixtures.FlightTests.setUp(self)
        self.panel.velocity_button = fixtures.Widget()
        self.panel.velocity_status = fixtures.Widget()
        self.panel.velocity_sample = None
        self.cf = self.panel.cf
        self.cf.param.values["stabilizer"]["controller"] = "1"
        self.cf.commander = SimpleNamespace(
            send_velocity_world_setpoint=lambda *args: self.calls.append(
                ("velocity", args)
            ),
            send_notify_setpoint_stop=lambda: self.calls.append(("notify",)),
            send_stop_setpoint=lambda: self.calls.append(("low_stop",)),
        )

    def ready(self):
        fixtures.FlightTests.ready(self)

    def hover(self):
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.flight.takeoff_ready_at = time.monotonic() - 1
        self.pose(0, 0, 0.3)

    def pose(self, x, y, z):
        self.panel.tracker.position = (x, z, -y)
        data = self.panel.diagnostic_sample[1]
        for axis, val in zip("XYZ", (x, y, z)):
            data[f"ext_pos.{axis}"] = data[f"stateEstimate.{axis.lower()}"] = val
        self.panel.diagnostic_sample = (time.monotonic(), data)
        self.panel.velocity_sample = (
            time.monotonic(),
            {
                "stateEstimate.vx": 0,
                "stateEstimate.vy": 0,
                "stateEstimate.vz": 0,
                "stateEstimate.yaw": 0,
            },
        )

    def test_cannot_activate_on_ground(self):
        self.flight.toggle_velocity(True)
        self.assertFalse(self.flight.velocity_active)
        self.assertFalse(self.calls)

    def test_requires_completed_takeoff_pid_and_settled_hover(self):
        self.hover()
        self.flight.takeoff_ready_at = time.monotonic() + 2
        self.flight.toggle_velocity(True)
        self.assertFalse(self.flight.velocity_active)
        self.flight.takeoff_ready_at -= 3
        self.cf.param.values["stabilizer"]["controller"] = "2"
        self.flight.toggle_velocity(True)
        self.assertFalse(self.flight.velocity_active)
        self.cf.param.values["stabilizer"]["controller"] = "1"
        self.panel.velocity_sample[1]["stateEstimate.vz"] = 0.2
        self.flight.toggle_velocity(True)
        self.assertFalse(self.flight.velocity_active)

    def test_tracking_capture_hold_and_resume_without_reference_reset(self):
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()
        self.assertEqual(self.calls[-1], ("velocity", (0, 0.5, 0, 0)))
        self.pose(0.1, 0.4, 0.28)
        self.flight.toggle_velocity(False)
        self.flight.velocity_tick()
        self.assertAlmostEqual(self.calls[-1][1][2], 0.02)
        self.assertEqual(self.calls[-1][1][:2], (0, 0))
        self.assertTrue(self.flight.velocity_active)
        self.assertFalse(self.flight.velocity_tracking)
        self.flight.toggle_velocity(True)
        self.assertEqual(self.flight.xy_commander.goal, (0, 5))
        self.assertEqual(self.flight.adapter.altitude, 0.3)

    def test_land_releases_priority_before_land_no_later_velocity(self):
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            self.flight.command(SimpleNamespace(name="LAND"))
            labels = [c[0] for c in self.calls]
            self.assertLess(labels.index("notify"), labels.index("land"))
            calls = len(self.calls)
            self.flight.velocity_tick()
            self.assertEqual(len(self.calls), calls)
            timer.call_args.args[1]()
        self.assertFalse(self.flight.velocity_active)
        self.assertFalse(self.flight.active)
        self.assertTrue(self.panel.allow_flight.isChecked())
        # A second flight remains possible; velocity mode requires a new click.
        self.pose(0, 1, 0)
        self.ready()
        self.flight.command(SimpleNamespace(name="TAKE_OFF"))
        self.assertTrue(self.flight.active)
        self.assertFalse(self.flight.velocity_active)

    def test_recorded_boundary_crossing_keeps_streaming_cbf_velocity(self):
        # Actual fault sample: raw h3=-.011208, quantized h3=-.01.
        self.flight.xy_commander = VxVyCommander(
            PGoalController(0.4),
            SwitchingCBFFilter(policy=1),
            goal=(0, 5),
            position_resolution=0.01,
        )
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()  # Initialize h3 at the valid origin.
        poses = (
            (0.39793816208839417, 1.4091458320617676, 0.3234662115573883),
            (0.41, 1.44, 0.31),  # A larger inward perturbation remains feasible.
            (0.43, 1.44, 0.30),
        )
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            for position in poses:
                self.pose(*position)
                count = sum(call[0] == "velocity" for call in self.calls)
                self.flight.velocity_tick()
                self.assertEqual(
                    sum(call[0] == "velocity" for call in self.calls), count + 1
                )
                vx, vy, vz, yawrate = self.calls[-1][1]
                h = self.flight.xy_commander.last_diagnostics["filter"][
                    "active_barrier_value"
                ]
                self.assertLess(h, 0)
                self.assertGreater(vx - vy, 0)
                self.assertGreaterEqual(vx - vy + h, -1e-9)
                self.assertLessEqual(math.hypot(vx, vy), 0.5 + 1e-9)
                self.assertAlmostEqual(vz, 0.3 - position[2])
                self.assertEqual(yawrate, 0)
                self.assertTrue(self.flight.active)
                self.assertTrue(self.flight.velocity_active)
                self.assertTrue(self.flight.velocity_tracking)
                self.assertFalse(self.flight.landing)
                self.assertTrue(self.panel.feeding)
                self.assertTrue(self.panel.allow_flight.isChecked())
            timer.assert_not_called()
        self.assertFalse(
            any(
                call[0] in ("land", "notify", "low_stop", "stop")
                for call in self.calls
            )
        )
        self.assertEqual(self.flight.xy_commander.cbf_filter.active_index, 2)
        self.assertEqual(self.flight.xy_commander.cbf_filter.switch_count, 0)

    def test_composed_recorded_crossing_keeps_client_streaming(self):
        self.flight.xy_commander = VxVyCommander(
            PGoalController(0.4), ComposedCBFFilter(), position_resolution=0.1
        )
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            for point in ((-0.03072590008378029, 0.8505234718322754), (0, 0.91)):
                self.pose(*point, 0.3)
                count = len(self.calls)
                self.flight.velocity_tick()
                self.assertEqual(len(self.calls), count + 1)
                self.assertEqual(self.calls[-1][0], "velocity")
                self.assertAlmostEqual(self.calls[-1][1][1], -0.03862738606426444)
                self.assertTrue(self.flight.velocity_active)
                self.assertTrue(self.flight.active)
                self.assertFalse(self.flight.landing)
                self.assertTrue(self.panel.feeding)
            timer.assert_not_called()
        self.assertFalse(
            any(c[0] in ("land", "notify", "low_stop", "stop") for c in self.calls)
        )

    def test_bncbf_negative_tied_barriers_keep_client_streaming(self):
        self.flight.xy_commander = VxVyCommander(
            PGoalController(0.4), BNCBFFilter(), position_resolution=0.01
        )
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            for y in (1.02, 1.03):
                self.pose(0, y, 0.3)
                count = len(self.calls)
                self.flight.velocity_tick()
                self.assertEqual(len(self.calls), count + 1)
                self.assertEqual(self.calls[-1][0], "velocity")
                vx, vy, _, _ = self.calls[-1][1]
                self.assertAlmostEqual(vx, 0)
                self.assertAlmostEqual(vy, 1 - y)
                self.assertTrue(self.flight.velocity_active)
                self.assertTrue(self.flight.active)
                self.assertFalse(self.flight.landing)
                self.assertTrue(self.panel.feeding)
            timer.assert_not_called()
        self.assertFalse(
            any(c[0] in ("land", "notify", "low_stop", "stop") for c in self.calls)
        )

    def test_actual_qp_infeasibility_is_explicit_and_never_requests_landing(self):
        self.flight.xy_commander = VxVyCommander(
            PGoalController(0.4), SwitchingCBFFilter(policy=1)
        )
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.velocity_tick()
        self.pose(0, 2, 0.3)  # h3=-1 requires vx-vy>=1, beyond the .5 speed disk.
        with patch("PyQt6.QtCore.QTimer.singleShot") as timer:
            self.flight.velocity_tick()
            timer.assert_not_called()
        self.assertFalse(self.flight.active)
        self.assertFalse(self.flight.velocity_active)
        self.assertFalse(self.flight.landing)
        self.assertFalse(any(call[0] == "land" for call in self.calls))
        self.assertIn("No velocity satisfies the CBF", self.panel.status.text)
        self.assertEqual(self.calls[-2:], [("low_stop",), ("stop",)])

    def test_cbf_failure_with_lost_position_feedback_keeps_emergency_abort(self):
        self.hover()
        self.flight.toggle_velocity(True)

        def lose_pose(*args, **kwargs):
            stamp, data = self.panel.diagnostic_sample
            self.panel.diagnostic_sample = (stamp - 1, data)
            raise CBFDomainError("outside initial region")

        with patch.object(
            self.flight.xy_commander, "command", side_effect=lose_pose
        ):
            self.flight.velocity_tick()
        self.assertFalse(self.flight.active)
        self.assertFalse(any(call[0] == "land" for call in self.calls))
        self.assertEqual(self.calls[-2:], [("low_stop",), ("stop",)])

    def test_infeasible_qp_cancels_previously_queued_velocity_without_landing(self):
        self.hover()
        self.flight.toggle_velocity(True)
        pending = []
        self.flight.radio.velocity = pending.append
        self.flight.velocity_tick()
        with patch.object(
            self.flight.xy_commander,
            "command",
            side_effect=CBFInfeasibleError("empty input set"),
        ):
            self.flight.velocity_tick()
        pending[0]()
        self.assertFalse(any(call[0] in ("velocity", "land") for call in self.calls))
        self.assertFalse(self.flight.velocity_active)
        self.assertFalse(self.flight.landing)
        self.assertEqual(self.calls[-2:], [("low_stop",), ("stop",)])

    def test_stale_telemetry_stops_low_level_mode(self):
        self.hover()
        self.flight.toggle_velocity(True)
        self.panel.velocity_sample = (
            time.monotonic() - 1,
            self.panel.velocity_sample[1],
        )
        self.flight.velocity_tick()
        self.assertFalse(self.flight.active)
        self.assertFalse(self.panel.allow_flight.isChecked())
        self.assertEqual(self.calls[-2:], [("low_stop",), ("stop",)])

    def test_loop_gap_aborts(self):
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.last_velocity_tick = time.monotonic() - 0.3
        self.flight.velocity_tick()
        self.assertFalse(self.flight.velocity_active)
        self.assertIn("gap", self.panel.status.text)

    def test_pending_velocity_cannot_run_after_land(self):
        self.hover()
        self.flight.toggle_velocity(True)
        pending = []
        self.flight.radio.velocity = pending.append
        self.flight.velocity_tick()
        with patch("PyQt6.QtCore.QTimer.singleShot"):
            self.flight.command(SimpleNamespace(name="LAND"))
        pending[0]()
        self.assertFalse(any(c[0] == "velocity" for c in self.calls))

    def test_abort_during_pending_handoff_still_stops_low_level_commander(self):
        self.hover()
        self.flight.toggle_velocity(True)
        actions = []
        original_action = self.flight.radio.action
        self.flight.radio.action = lambda *args, **kwargs: actions.append(
            (args, kwargs)
        )
        with patch("PyQt6.QtCore.QTimer.singleShot"):
            self.flight.command(SimpleNamespace(name="LAND"))
        self.assertFalse(self.flight.velocity_active)
        self.assertTrue(self.flight.low_level_owned)
        self.flight.abort("Fault before landing handoff")
        # Execute the pending land callback after cancellation. The generation
        # guard rejects it.
        actions[0][0][1]()
        actions[-1][0][1]()
        self.assertEqual(self.calls[-2:], [("low_stop",), ("stop",)])
        self.assertFalse(any(c[0] == "land" for c in self.calls))
        self.flight.radio.action = original_action

    def test_flight_abort_resets_pi_state(self):
        pi = PIGoalController()
        self.flight.xy_commander = VxVyCommander(nominal_controller=pi)
        self.hover()
        self.flight.toggle_velocity(True)
        pi.integral = (0.1, -0.1)
        self.flight.abort("Test abort")
        self.assertEqual(pi.integral, (0, 0))

    def test_direction_buttons_cannot_override_velocity_mode(self):
        self.hover()
        self.flight.toggle_velocity(True)
        self.flight.command(SimpleNamespace(name="FORWARD"))
        self.assertFalse(any(c[0] == "other" for c in self.calls))


class ButtonIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_real_button_tracks_then_holds_and_land_clears_button(self):
        from mocap_client.mocap_panel import MocapPanel
        from mocap_client.radio_worker import InlineRadio

        fixture = VelocityFlightTests()
        fixture.setUp()
        fixture.hover()
        old = fixture.panel
        cf = fixture.cf
        cf.param.request_param_update = lambda name: None
        cf.extpos = SimpleNamespace(send_extpos=lambda *args: None)
        panel = MocapPanel(cf, radio=InlineRadio(cf))
        panel.timer.stop()
        try:
            panel.tracker = old.tracker
            panel.feeding = True
            panel.allow_flight.setChecked(True)
            panel.diagnostic_sample = old.diagnostic_sample
            panel.velocity_sample = old.velocity_sample
            panel.flight = fixture.flight
            fixture.flight.panel = panel
            panel.client = SimpleNamespace(
                marker_sample=(time.monotonic(), 2, [(0, 0.3, 0)]),
                data_thread=SimpleNamespace(is_alive=lambda: True),
            )
            panel.velocity_button.click()
            self.assertEqual(panel.velocity_button.text(), "Horizon_Vel_CMD")
            self.assertTrue(panel.flight.velocity_tracking)
            panel.tick()
            self.assertEqual(fixture.calls[-1], ("velocity", (0, 0.5, 0, 0)))
            panel.velocity_button.click()
            self.assertFalse(panel.velocity_button.isChecked())
            self.assertFalse(panel.flight.velocity_tracking)
            self.assertTrue(panel.flight.velocity_active)
            with patch("PyQt6.QtCore.QTimer.singleShot"):
                panel.flight.command(SimpleNamespace(name="LAND"))
            self.assertFalse(panel.flight.velocity_active)
        finally:
            panel.client = None
            panel.shutdown()
            panel.deleteLater()


if __name__ == "__main__":
    unittest.main()
