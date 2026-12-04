"""Connect cfclient's command buttons to checked external-position feedback."""

import math
import time

from switching_cbf_qp.cbf_filters import (
    BNCBFFilter,
    ComposedCBFFilter,
    SwitchingCBFFilter,
)
from switching_cbf_qp.nominal_controllers import PGoalController, PIGoalController
from switching_cbf_qp.single_integrator_controller import VxVyCommander

from .marker_tracking import z_up
from .radio_worker import InlineRadio
from .velocity_setpoint_adapter import VelocityAdapter


class MocapFlight:
    def __init__(self, panel, tab, joystick_present=None):
        self.panel, self.tab, self.cf = panel, tab, panel.cf
        self.radio = getattr(panel, "radio", None) or InlineRadio(self.cf)
        self.adapter = VelocityAdapter()

        # Pick the corresponding nominal controller and the CBF filter
        # here:
        self.xy_commander = VxVyCommander(
            nominal_controller=PGoalController(kp=0.4),
            # cbf_filter=None,
            cbf_filter=SwitchingCBFFilter(
                policy=1,
            ),
            # cbf_filter=SwitchingCBFFilter(
            #     policy=2,
            # ),
            # cbf_filter=BNCBFFilter(),
            # cbf_filter=ComposedCBFFilter(
            #     smoothing=5.0,
            # ),
            goal=(0, 5),
            max_speed=0.5,
            position_resolution=0.1,
        )

        self.tracking_goal = self.xy_commander.goal
        self.velocity_active = False
        self.low_level_owned = False
        self.velocity_tracking = False
        self.velocity_generation = 0
        self.last_velocity_tick = None
        self.last_velocity_command = None
        self.last_velocity_log = 0
        self.takeoff_ready_at = None
        self.active = False
        self.landing = False
        self.stable_since = None
        self.generation = 0
        self.original_command = tab._flight_command
        if joystick_present is None:
            # JoystickReader is not a singleton: constructing it starts another
            # discovery thread. Reuse MainUI's already-running input reader.
            reader = tab._helper.inputDeviceReader
            joystick_present = lambda: bool(reader.available_devices())
        self.joystick_present = joystick_present
        tab._update_flight_commander = self.refresh
        tab._flight_command = self.command

    def reason(self, now):
        p = self.panel
        # Snapshot both asynchronous producers before measuring their ages.
        sample = p.sample()
        diagnostic = p.diagnostic_sample
        now = time.monotonic()
        if not self.cf.is_connected() or not self.cf.param.is_updated:
            return "Connect the drone and wait for parameters"
        if self.tab._can_fly_deprecated == 0:
            return "The drone reports flight is not possible"
        if self.joystick_present():
            return (
                "Disconnect the Xbox pad; controller input conflicts "
                "with command flight"
            )
        if not p.allow_flight.isChecked():
            return (
                "Verify XYZ and yaw, then check Enable command flight "
                "in the Mocap panel"
            )
        if not p.feeding or p.tracker.origin is None:
            return "Start the mocap XYZ feed first"
        if str(self.cf.param.values.get("stabilizer", {}).get("estimator")) != "2":
            return "The drone must use estimator 2 (Kalman)"
        if sample is None or not 0 <= now - sample[0] <= p.tracker.max_age:
            return "Mocap tracking is stale"
        if diagnostic is None or not 0 <= now - diagnostic[0] <= 0.4:
            return "Waiting for fresh drone position telemetry"
        data = diagnostic[1]
        received = tuple(data[f"ext_pos.{a}"] for a in "XYZ")
        estimated = tuple(data[f"stateEstimate.{a}"] for a in "xyz")
        target = z_up(p.tracker.position, p.tracker.origin)
        if not all(math.isfinite(v) for v in (*target, *received, *estimated)):
            return "Invalid position feedback"
        if math.dist(target, received) > 0.2:
            return "Drone received XYZ does not match the mocap feed"
        if math.dist(received, estimated) > 0.2:
            return "Drone estimated XYZ has not converged to received XYZ"
        return None

    def refresh(self, connected=True):
        now = time.monotonic()
        reason = self.reason(now) if connected else "Drone disconnected"
        if reason:
            self.stable_since = None
            if self.active:
                self.abort(reason)
        elif self.stable_since is None:
            self.stable_since = now
        if reason is None and not self.active and now - self.stable_since < 1:
            reason = "Waiting for one second of consistent position feedback"
        self.tab.commanderBox.setEnabled(reason is None)
        self.tab.commanderBox.setToolTip(reason or "Mocap command flight ready")
        self.panel.flight_status.setText(
            reason or "Command flight ready: Take off targets 0.30 m"
        )

    def velocity_feedback(self):
        sample = getattr(self.panel, "velocity_sample", None)
        if sample is None or not 0 <= time.monotonic() - sample[0] <= 0.3:
            raise ValueError("Waiting for fresh velocity/yaw telemetry")
        data = sample[1]
        values = tuple(
            data[key]
            for key in (
                "stateEstimate.vx",
                "stateEstimate.vy",
                "stateEstimate.vz",
                "stateEstimate.yaw",
            )
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid velocity/yaw telemetry")
        return values

    def toggle_velocity(self, enabled):
        try:
            reason = self.reason(time.monotonic())
            if reason:
                raise ValueError(reason)
            if not self.active or self.landing:
                raise ValueError(
                    "Take off and hover before enabling Horizon_Vel_CMD"
                )
            if not enabled:
                if self.velocity_active:
                    data = self.panel.diagnostic_sample[1]
                    self.xy_commander.set_goal(
                        data["stateEstimate.x"], data["stateEstimate.y"]
                    )
                    self.velocity_tracking = False
                    self.velocity_generation += 1
                    self.radio.clear_velocity()
                    self.panel.velocity_status.setText(
                        "Velocity hold at current X/Y; Land remains available"
                    )
                return
            if not self.velocity_active:
                if (
                    self.takeoff_ready_at is None
                    or time.monotonic() < self.takeoff_ready_at
                ):
                    raise ValueError(
                        "Wait for takeoff to finish and hover to settle"
                    )
                if (
                    str(self.cf.param.values.get("stabilizer", {}).get("controller"))
                    != "1"
                ):
                    raise ValueError(
                        "Velocity experiment requires "
                        "stabilizer.controller = 1 (PID)"
                    )
                vx, vy, vz, yaw = self.velocity_feedback()
                z = self.panel.diagnostic_sample[1]["stateEstimate.z"]
                if abs(z - 0.3) > 0.08 or abs(vz) > 0.08 or math.hypot(vx, vy) > 0.1:
                    raise ValueError(
                        "Wait for a settled hover near the 0.30 m takeoff height"
                    )
                self.adapter.capture_hover(z, yaw)
                self.velocity_active = True
                self.low_level_owned = True
                self.last_velocity_tick = None
            self.velocity_generation += 1
            self.radio.clear_velocity()
            self.xy_commander.set_goal(*self.tracking_goal)
            self.velocity_tracking = True
            self.panel.velocity_status.setText(
                f"Tracking ({self.tracking_goal[0]:g}, {self.tracking_goal[1]:g}, "
                f"{self.adapter.altitude:.3f}) m; uncheck to hold, Land to descend"
            )
            if getattr(self.panel, "diagnostics", None) is not None:
                self.panel.diagnostics.event(
                    "velocity_start",
                    altitude=self.adapter.altitude,
                    heading_deg=self.adapter.heading,
                    goal=self.xy_commander.goal,
                )
        except Exception as error:
            self.panel.velocity_button.setChecked(self.velocity_tracking)
            self.panel.velocity_status.setText(
                f"Velocity activation blocked: {error}"
            )

    def velocity_tick(self):
        if not self.velocity_active:
            return
        try:
            now = time.monotonic()
            if (
                str(self.cf.param.values.get("stabilizer", {}).get("controller"))
                != "1"
            ):
                raise ValueError("PID controller changed during velocity control")
            if (
                self.last_velocity_tick is not None
                and now - self.last_velocity_tick > 0.2
            ):
                raise ValueError("Velocity command loop gap exceeded 0.20 s")
            self.last_velocity_tick = now
            _, _, _, yaw = self.velocity_feedback()
            data = self.panel.diagnostic_sample[1]
            vx, vy = self.xy_commander.command(
                data["stateEstimate.x"], data["stateEstimate.y"]
            )
            command = self.adapter.command(vx, vy, data["stateEstimate.z"], yaw)
            self.last_velocity_command = command
            token = self.velocity_generation

            def send():
                if (
                    self.active
                    and self.velocity_active
                    and token == self.velocity_generation
                ):
                    self.cf.commander.send_velocity_world_setpoint(*command)

            self.radio.velocity(send)
            if (
                getattr(self.panel, "diagnostics", None) is not None
                and now - self.last_velocity_log >= 0.1
            ):
                self.last_velocity_log = now
                self.panel.diagnostics.event(
                    "velocity_control",
                    command=command,
                    goal=self.xy_commander.goal,
                    upper_position=self.xy_commander.last_position,
                    position_resolution=self.xy_commander.position_resolution,
                    controller=self.xy_commander.last_diagnostics,
                    altitude_ref=self.adapter.altitude,
                    heading_ref_deg=self.adapter.heading,
                    position=tuple(data[f"stateEstimate.{a}"] for a in "xyz"),
                    feedback=self.panel.velocity_sample[1],
                    feedback_age_s=now - self.panel.velocity_sample[0],
                )
        except Exception as error:
            self.abort(f"Velocity tracking stopped: {error}")

    def cancel_velocity(self):
        was_active = self.velocity_active
        self.velocity_active = self.velocity_tracking = False
        self.velocity_generation += 1
        self.last_velocity_tick = self.last_velocity_command = None
        self.adapter.reset()
        self.xy_commander.reset()
        self.radio.clear_velocity()
        if hasattr(self.panel, "velocity_button"):
            self.panel.velocity_button.setChecked(False)
            self.panel.velocity_status.setText(
                "Velocity control inactive; take off and hover first"
            )
        return was_active

    def abort(self, reason):
        if getattr(self.panel, "diagnostics", None) is not None:
            self.panel.diagnostics.event(
                "flight_abort", reason=reason, **self.panel.diagnostic_snapshot()
            )
        self.cancel_velocity()
        had_velocity, self.low_level_owned = self.low_level_owned, False
        self.takeoff_ready_at = None
        self.generation += 1
        was_active, self.active = self.active, False
        self.landing = False
        self.stable_since = None
        if was_active:
            try:
                if not self.cf.is_connected():
                    raise RuntimeError(
                        "radio disconnected; stop command cannot be delivered"
                    )

                def stop():
                    if had_velocity:
                        self.cf.commander.send_stop_setpoint()
                    self.cf.high_level_commander.stop()

                self.radio.action("motor stop", stop, priority=True)
                reason += "; motor-stop command requested"
            except Exception as error:
                reason += f"; stop failed: {error}"
        self.panel.allow_flight.setChecked(False)
        self.panel.status.setText(reason)

    def complete_landing(self, token):
        if token != self.generation or not self.active or not self.landing:
            return
        try:
            if not self.cf.is_connected():
                raise RuntimeError("Radio disconnected before landing completed")
            self.radio.action(
                "landing motor stop",
                self.cf.high_level_commander.stop,
                priority=True,
            )
        except Exception as error:
            self.abort(f"Landing stop failed: {error}")
            return
        self.cancel_velocity()
        self.low_level_owned = False
        self.takeoff_ready_at = None
        self.active = self.landing = False
        self.generation += 1
        self.stable_since = None
        self.panel.status.setText("Landing complete; XYZ feed continues")
        self.refresh()

    def _begin_landing(self, z):
        """Release velocity ownership and request the existing high-level landing."""
        from PyQt6.QtCore import QTimer

        if not self.active:
            return
        if self.landing:
            self.panel.status.setText("Landing already in progress")
            return
        self.cancel_velocity()
        had_velocity = self.low_level_owned
        duration = max(1.0, max(0.0, z) / 0.2)
        self.landing = True
        token = self.generation

        def land():
            if self.active and token == self.generation:
                if had_velocity:
                    self.cf.commander.send_notify_setpoint_stop()
                    self.cf.param.set_value("commander.enHighLevel", "1")
                self.cf.high_level_commander.land(0, duration, yaw=0.0)
                self.low_level_owned = False

        self.radio.action("land", land, priority=had_velocity)

        def finish():
            self.complete_landing(token)

        QTimer.singleShot(round((duration + 0.5) * 1000), finish)
        self.panel.status.setText("Landing commanded at 0.20 m/s")

    def command(self, action):
        name = action.name
        self.refresh()
        if not self.tab.commanderBox.isEnabled():
            self.panel.status.setText(self.tab.commanderBox.toolTip())
            return
        data = self.panel.diagnostic_sample[1]
        z = data["stateEstimate.z"]
        try:
            if name == "TAKE_OFF":
                if self.active:
                    self.panel.status.setText("Flight already active; use Land")
                    return
                # HLC takeoff holds current X/Y. The origin defines floor height.
                # Reject an invalid ground request without aborting the XYZ session.
                if abs(z) > 0.1:
                    self.panel.status.setText(
                        "Takeoff blocked: place the drone on the "
                        "calibrated floor (Z within 0.10 m)"
                    )
                    return
                yaw = self.tab._helper.pose_logger.pose[5]
                if not math.isfinite(yaw) or abs((yaw + 180) % 360 - 180) > 15:
                    self.panel.status.setText(
                        "Takeoff blocked: yaw must be within 15 degrees "
                        "of zero at the +Motive X heading"
                    )
                    return
                self.takeoff_ready_at = None
                self.active = True
                self.generation += 1
                token = self.generation

                def takeoff():
                    if self.active and token == self.generation:
                        self.cf.param.set_value("commander.enHighLevel", "1")
                        if self.active and token == self.generation:
                            self.cf.high_level_commander.takeoff(0.3, 2.0, yaw=0.0)
                            self.takeoff_ready_at = time.monotonic() + 3.0

                self.radio.action("takeoff", takeoff)
                self.panel.status.setText("Takeoff commanded: 0.30 m over 2 seconds")
            elif name == "LAND":
                self._begin_landing(z)
            elif self.active and not self.landing:
                if self.velocity_active:
                    self.panel.status.setText(
                        "Use Horizon_Vel_CMD to track/hold, or Land; "
                        "direction buttons are inactive"
                    )
                    return
                token = self.generation
                self.radio.action(
                    "move",
                    lambda: (
                        self.original_command(action)
                        if self.active and token == self.generation
                        else None
                    ),
                )
        except Exception as error:
            self.abort(f"Command flight stopped: {error}")
