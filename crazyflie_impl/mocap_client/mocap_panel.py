"""Qt controls and telemetry for the Crazyflie motion-capture session."""

import logging
import math
import socket
import time

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from natnet_receiver.marker_receiver import MarkerClient

from .marker_tracking import MarkerTracker, TrackingError, z_up
from .radio_worker import RadioWorker

logger = logging.getLogger(__name__)
SET_ORIGIN_LABEL = "Set Selected Marker as Origin"
START_RECEPTION_LABEL = "Start MoCap Reception"
STOP_XYZ_FEED_LABEL = "Stop XYZ Feed"


class MocapPanel(QWidget):
    def __init__(
        self, cf, parent=None, radio=None, *, diagnostics=None, settings=None
    ):
        super().__init__(parent)
        self.cf = cf
        self.radio = radio or RadioWorker(cf)
        self.diagnostics = diagnostics
        self.settings = settings
        self.last_state_log = 0
        self.client = None
        self.tracker = MarkerTracker()
        self.saved_origin = None
        self.feeding = False
        self.initializing = False
        self.init_deadline = 0
        self.sent = 0
        self.preview_time = 0
        self.status_time = 0
        self.init_generation = 0
        self.reset_asserted = False
        self.was_connected = cf.is_connected()
        self.last_param_read = 0
        self.diagnostic_log = None
        self.diagnostic_sample = None
        self.diagnostic_error = ""
        self.last_diagnostic_attempt = 0
        self.velocity_log = None
        self.velocity_sample = None
        self.velocity_error = ""
        self.last_velocity_log_attempt = 0
        self.flight = None
        self.last_flight_error = ""
        layout = QVBoxLayout(self)
        receiver = QGroupBox("NatNet Receiver")
        panel_font = self.font()
        heading_size = (
            f"{max(1, panel_font.pointSizeF() - 1):g}pt"
            if panel_font.pointSizeF() > 0
            else f"{max(1, panel_font.pixelSize() - 1)}px"
        )
        heading_style = f"QGroupBox {{ font-size: {heading_size}; }}"
        receiver.setStyleSheet(heading_style)
        form = QFormLayout(receiver)
        self.server = QLineEdit()
        self.local = QLineEdit()
        self.cast_type = QComboBox()
        self.cast_type.setAccessibleName("NatNet streaming mode")
        self.cast_type.addItem("Multicast", True)
        self.cast_type.addItem("Unicast", False)
        form.addRow("Motive IP", self.server)
        form.addRow("Local interface IP", self.local)
        self.network_button = QPushButton(START_RECEPTION_LABEL)
        self.network_button.clicked.connect(self.toggle_network)
        reception_controls = QHBoxLayout()
        reception_controls.addWidget(self.network_button, 1)
        reception_controls.addWidget(self.cast_type)
        form.addRow(reception_controls)
        layout.addWidget(receiver)

        position_sync = QGroupBox("Position Sync")
        position_sync.setStyleSheet(heading_style)
        position_layout = QVBoxLayout(position_sync)
        self.raw = QTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setMaximumHeight(145)
        position_layout.addWidget(self.raw)
        self.index = QSpinBox()
        self.index.setMaximum(10000)
        selection = QFormLayout()
        selection.addRow("Initial marker index", self.index)
        position_layout.addLayout(selection)
        resting_hint = QLabel(
            "Before setting the origin or resuming, place the drone level at rest "
            "with thrust at zero and its nose toward Motive +X."
        )
        resting_hint.setWordWrap(True)
        position_layout.addWidget(resting_hint)
        self.feed_button = QPushButton(SET_ORIGIN_LABEL)
        self.feed_button.clicked.connect(self.toggle_feed)
        position_layout.addWidget(self.feed_button)
        self.resume_button = QPushButton("Resume XYZ at Rest (Keep Origin)")
        self.resume_button.clicked.connect(self.resume_feed)
        position_layout.addWidget(self.resume_button)
        self.status = QLabel(
            "Reception stopped. Connect the drone using the client's radio link."
        )
        self.status.setWordWrap(True)
        position_layout.addWidget(self.status)
        self.converted = QLabel("Crazyflie XYZ: —")
        position_layout.addWidget(self.converted)
        self.estimator_status = QLabel("Drone estimator: not connected")
        position_layout.addWidget(self.estimator_status)
        self.uplink_status = QLabel("Drone received XYZ: waiting for telemetry")
        position_layout.addWidget(self.uplink_status)
        self.estimate_status = QLabel("Drone estimated XYZ: waiting for telemetry")
        position_layout.addWidget(self.estimate_status)
        layout.addWidget(position_sync)

        command_control = QGroupBox("Command Control")
        command_control.setStyleSheet(heading_style)
        command_layout = QVBoxLayout(command_control)
        self.allow_flight = QCheckBox("Enable Command Flight")
        self.allow_flight.setToolTip(
            "Verify XYZ and yaw before enabling command flight. "
            "Tracking loss stops the motors."
        )
        command_layout.addWidget(self.allow_flight)
        self.flight_status = QLabel(
            "Command flight unavailable until the XYZ feed is verified"
        )
        self.flight_status.setWordWrap(True)
        command_layout.addWidget(self.flight_status)
        self.velocity_button = QPushButton("Horizon_Vel_CMD")
        self.velocity_button.setCheckable(True)
        self.velocity_button.setToolTip(
            "After takeoff: track the configured world X/Y goal; "
            "click again to hold current X/Y. Land ends velocity control."
        )
        self.velocity_button.clicked.connect(self.toggle_velocity)
        command_layout.addWidget(self.velocity_button)
        self.velocity_status = QLabel(
            "Velocity control inactive; take off and hover first"
        )
        self.velocity_status.setWordWrap(True)
        command_layout.addWidget(self.velocity_status)
        self.motor_stop = QPushButton("Stop Motors")
        self.motor_stop.clicked.connect(self.stop_motors)
        command_layout.addWidget(self.motor_stop)
        layout.addWidget(command_control)

        self.last_feed_stop = QLabel("Last feed stop: —")
        self.last_feed_stop.setWordWrap(True)
        layout.addWidget(self.last_feed_stop)
        if self.diagnostics is not None:
            log_hint = QLabel(f"Session log: {self.diagnostics.path}")
            log_hint.setWordWrap(True)
            layout.addWidget(log_hint)
        note = QLabel(
            "Motive Y-up, meters → Crazyflie (X, −Z, Y).\n"
            "Origin is the selected marker's resting position.\n"
            "Horizon_Vel_CMD tracks the configured goal at the captured "
            "hover altitude/yaw."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        if self.settings is not None:
            self._load_settings()
            self.server.editingFinished.connect(self._save_settings)
            self.local.editingFinished.connect(self._save_settings)
            self.cast_type.currentIndexChanged.connect(self._save_settings)
            self.index.valueChanged.connect(self._save_settings)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(20)

    def _load_settings(self):
        self.server.setText(self.settings.value("motive_ip", "", type=str))
        self.local.setText(self.settings.value("local_ip", "", type=str))
        self.cast_type.setCurrentText(
            self.settings.value("cast_type", "Multicast", type=str)
        )
        try:
            self.index.setValue(self.settings.value("marker_index", 0, type=int))
        except (TypeError, ValueError, OverflowError):
            self.index.setValue(0)

    def _save_settings(self):
        if self.settings is None:
            return
        self.settings.setValue("motive_ip", self.server.text().strip())
        self.settings.setValue("local_ip", self.local.text().strip())
        self.settings.setValue("cast_type", self.cast_type.currentText())
        self.settings.setValue("marker_index", self.index.value())
        self.settings.sync()

    def toggle_velocity(self, checked):
        if self.flight is None:
            self.velocity_button.setChecked(False)
            self.velocity_status.setText("Flight Control tab is unavailable")
            return
        self.flight.toggle_velocity(checked)

    def sample(self):
        return getattr(self.client, "marker_sample", None)

    def update_tracker(self):
        if self.tracker.origin is None:
            return None
        history = getattr(self.client, "marker_samples_after", None)
        if history is not None:
            samples = history(self.tracker.timestamp)
            if samples:
                return self.tracker.update_batch(samples, time.monotonic())
        sample = self.sample()
        return self.tracker.update(sample, time.monotonic())

    def stop_feed(self, reason):
        logger.info("Mocap feed: %s", reason)
        if self.diagnostics is not None:
            self.diagnostics.event(
                "feed_stop", reason=reason, **self.diagnostic_snapshot()
            )
        self.radio.clear_positions()
        if self.flight is not None and self.flight.active:
            self.flight.abort(reason)
        self.init_generation += 1
        self.feeding = self.initializing = False
        if self.reset_asserted:
            if self.cf.is_connected():
                try:
                    self.cf.param.set_value("kalman.resetEstimation", "0")
                except Exception:
                    reason += " Reconnect before initializing again."
            self.reset_asserted = False
        self.feed_button.setText(SET_ORIGIN_LABEL)
        self.status.setText(reason)
        self.last_feed_stop.setText(f"Last feed stop: {reason}")

    def stop_network(self):
        self.stop_feed("Reception stopped; position feed stopped.")
        self.tracker.clear()
        self.saved_origin = None
        client, self.client = self.client, None
        if client is not None:
            client.stop_threads = True
            if client.data_socket is not None:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as wake:
                        wake.sendto(
                            b"",
                            (
                                client.local_ip_address,
                                client.data_socket.getsockname()[1],
                            ),
                        )
                except OSError:
                    pass
            if client.data_socket is not None and client.command_socket is not None:
                client.shutdown()
            else:
                for sock in (client.data_socket, client.command_socket):
                    if sock is not None:
                        sock.close()
        self.network_button.setText(START_RECEPTION_LABEL)

    def toggle_network(self):
        if self.client is not None:
            self.stop_network()
            return
        server = self.server.text().strip()
        local = self.local.text().strip()
        if not server or not local:
            self.status.setText("Enter the Motive IP and the local interface IP.")
            return
        try:
            self.client = MarkerClient()
            self.client.set_server_address(server)
            self.client.set_client_address(local)
            self.client.set_use_multicast(self.cast_type.currentData())
            if not self.client.run():
                raise RuntimeError("Could not start NatNet receiver")
            self.network_button.setText("Stop MoCap Reception")
            self.status.setText("Waiting for Motive frames…")
        except Exception as error:
            self.stop_network()
            self.status.setText(str(error))

    def resume_feed(self):
        try:
            if self.flight is not None and self.flight.active:
                raise ValueError(
                    "Resume is available only at rest, after flight has stopped"
                )
            if self.feeding or self.initializing:
                raise ValueError("XYZ feed is already active or initializing")
            if not self.cf.is_connected() or not self.cf.param.is_updated:
                raise ValueError("Connect the drone and wait for parameters first")
            if (
                str(self.cf.param.values.get("stabilizer", {}).get("estimator"))
                != "2"
            ):
                raise ValueError("Select and initialize the Kalman estimator first")
            position = self.tracker.resume_at_rest(
                self.sample(),
                self.index.value(),
                time.monotonic(),
                self.saved_origin,
            )
            self.radio.position(position)
            self.sent += 1
            self.feeding = True
            self.feed_button.setText(STOP_XYZ_FEED_LABEL)
            self.last_feed_stop.setText("Last feed stop: —")
            self.status.setText(
                "XYZ feed resumed with the existing origin; estimator was not reset"
            )
        except Exception as error:
            self.status.setText(f"Resume failed: {error}")

    def toggle_feed(self):
        if self.feeding or self.initializing:
            self.stop_feed("XYZ feed stopped.")
            return
        if self.flight is not None and self.flight.active:
            self.status.setText("Land before setting a new resting origin.")
            return
        try:
            if not self.cf.is_connected() or not self.cf.param.is_updated:
                raise ValueError(
                    "Connect the drone and wait for its parameters first."
                )
            required = [("stabilizer", "estimator")] + [
                ("kalman", key)
                for key in (
                    "initialX",
                    "initialY",
                    "initialZ",
                    "initialYaw",
                    "resetEstimation",
                )
            ]
            for group, key in required:
                if key not in self.cf.param.values.get(group, {}):
                    raise ValueError(f"Firmware does not expose {group}.{key}")
            self.tracker.capture(self.sample(), self.index.value(), time.monotonic())
            self.saved_origin = None
            self.allow_flight.setChecked(False)
            self.converted.setText("Crazyflie XYZ: 0.000, 0.000, 0.000 m")
            self.cf.param.set_value("stabilizer.estimator", "2")
            for key in ("initialX", "initialY", "initialZ", "initialYaw"):
                self.cf.param.set_value(f"kalman.{key}", "0")
            self.initializing = True
            self.init_deadline = time.monotonic() + 4
            self.sent = 0
            self.feed_button.setText(STOP_XYZ_FEED_LABEL)
            self.status.setText("Selecting Kalman estimator…")
            logger.info("Mocap: requested estimator=2 and zero initial position/yaw")
        except Exception as error:
            self.stop_feed(str(error))

    def finish_reset(self, generation):
        if generation != self.init_generation or not self.initializing:
            return
        try:
            if not self.cf.is_connected() or self.tracker.origin is None:
                raise ValueError(
                    "Connection or marker lost during estimator initialization"
                )
            self.cf.param.set_value("kalman.resetEstimation", "0")
            self.reset_asserted = False
            self.saved_origin = self.tracker.origin
            self.initializing = False
            self.feeding = True
            self.last_feed_stop.setText("Last feed stop: —")
            self.status.setText(
                "XYZ feed active. Compare with Flight Control's estimated XYZ."
            )
        except Exception as error:
            self.stop_feed(str(error))

    def tick(self):
        if self.diagnostics is not None:
            self.diagnostics.heartbeat()
        try:
            radio_errors = self.radio.errors()
            if radio_errors:
                self.stop_feed(
                    "Radio transmission failed: " + "; ".join(radio_errors)
                )
            self._tick()
        except Exception as error:
            logger.exception("Mocap position update failed")
            self.stop_feed(f"Position feed stopped: {error}")
        if self.flight is not None:
            try:
                self.flight.refresh()
                self.flight.velocity_tick()
                self.last_flight_error = ""
            except Exception as error:
                # Readiness must fail closed without interrupting estimator input.
                message = str(error)
                if message != self.last_flight_error:
                    logger.exception("Mocap command-flight readiness check failed")
                self.last_flight_error = message
                self.flight.tab.commanderBox.setEnabled(False)
                self.flight_status.setText(f"Command flight unavailable: {error}")
                if self.flight.active:
                    self.flight.abort(f"Flight readiness check failed: {error}")
        if (
            self.diagnostics is not None
            and time.monotonic() - self.last_state_log >= 1
        ):
            self.last_state_log = time.monotonic()
            self.diagnostics.event("state", **self.diagnostic_snapshot())

    def diagnostic_snapshot(self):
        sample = self.sample()
        diagnostic = self.diagnostic_sample
        now = time.monotonic()
        points = [] if sample is None else sample[2]
        nearest = []
        tab = None if self.flight is None else self.flight.tab
        pose = None if tab is None else tab._helper.pose_logger.pose
        if self.tracker.position is not None:
            nearest = sorted(
                (math.dist(self.tracker.position, p), p)
                for p in points
                if len(p) == 3 and all(math.isfinite(v) for v in p)
            )[:5]
        return {
            "feeding": self.feeding,
            "initializing": self.initializing,
            "flight_active": self.flight is not None and self.flight.active,
            "velocity_active": self.flight is not None
            and self.flight.velocity_active,
            "velocity_tracking": self.flight is not None
            and self.flight.velocity_tracking,
            "velocity_command": (
                None if self.flight is None else self.flight.last_velocity_command
            ),
            "velocity_feedback": (
                None if self.velocity_sample is None else self.velocity_sample[1]
            ),
            "velocity_feedback_age_s": (
                None
                if self.velocity_sample is None
                else now - self.velocity_sample[0]
            ),
            "frame": None if sample is None else sample[1],
            "marker_count": len(points),
            "points_first_10": points[:10],
            "nearest_candidates": nearest,
            "origin": self.saved_origin,
            "selected_position": self.tracker.position,
            "tracking_failure": self.tracker.last_failure,
            "attitude_rpy_deg": None if pose is None else pose[3:],
            "can_fly": None if tab is None else tab._can_fly_deprecated,
            "supervisor_bits": (
                None
                if tab is None
                else getattr(tab, "_supervisor_info_bitfield", None)
            ),
            "mocap_age_s": None if sample is None else now - sample[0],
            "telemetry_age_s": None if diagnostic is None else now - diagnostic[0],
            "telemetry": None if diagnostic is None else diagnostic[1],
            "estimator": self.cf.param.values.get("stabilizer", {}).get("estimator"),
            **self.radio.snapshot(),
        }

    def stop_motors(self):
        try:
            if self.flight is not None:
                self.flight.abort("Stop motors requested")
            if self.cf.is_connected():
                self.radio.action(
                    "emergency stop",
                    self.cf.supervisor.send_emergency_stop,
                    priority=True,
                )
                self.status.setText(
                    "Emergency motor stop requested; reboot may be required"
                )
        except Exception as error:
            self.status.setText(f"Could not send emergency stop: {error}")

    def start_diagnostics(self):
        from cflib.crazyflie.log import LogConfig

        config = LogConfig("Mocap diagnostic", 100)
        for name in (
            "ext_pos.X",
            "ext_pos.Y",
            "ext_pos.Z",
            "stateEstimate.x",
            "stateEstimate.y",
            "stateEstimate.z",
        ):
            if self.cf.log.toc.get_element_by_complete_name(name) is None:
                self.diagnostic_error = f"Firmware log variable unavailable: {name}"
                return
            config.add_variable(name, "float")

        def received(timestamp, data, logconf):
            self.diagnostic_sample = (time.monotonic(), dict(data))

        def failed(logconf, message):
            self.diagnostic_error = str(message)

        config.data_received_cb.add_callback(received)
        config.error_cb.add_callback(failed)
        self.cf.log.add_config(config)
        self.diagnostic_log = config
        config.start()

    def start_velocity_log(self):
        from cflib.crazyflie.log import LogConfig

        config = LogConfig("Velocity feedback", 100)
        for name in (
            "stateEstimate.vx",
            "stateEstimate.vy",
            "stateEstimate.vz",
            "stateEstimate.yaw",
        ):
            if self.cf.log.toc.get_element_by_complete_name(name) is None:
                raise ValueError(f"Firmware log variable unavailable: {name}")
            config.add_variable(name, "float")

        def received(timestamp, data, logconf):
            self.velocity_sample = (time.monotonic(), dict(data))

        config.data_received_cb.add_callback(received)
        config.error_cb.add_callback(
            lambda logconf, message: setattr(self, "velocity_error", str(message))
        )
        self.cf.log.add_config(config)
        self.velocity_log = config
        config.start()

    def update_diagnostics(self, now, connected):
        if not connected:
            self.estimator_status.setText("Drone estimator: not connected")
            self.uplink_status.setText("Drone received XYZ: not connected")
            self.estimate_status.setText("Drone estimated XYZ: not connected")
            self.diagnostic_log = None
            self.diagnostic_sample = None
            self.velocity_log = None
            self.velocity_sample = None
            return
        if (
            hasattr(self.cf, "log")
            and self.cf.param.is_updated
            and self.velocity_log is None
            and now - self.last_velocity_log_attempt >= 5
        ):
            self.last_velocity_log_attempt = now
            try:
                self.start_velocity_log()
            except Exception as error:
                self.velocity_error = str(error)
                self.velocity_status.setText(
                    f"Velocity feedback unavailable: {error}"
                )
        value = self.cf.param.values.get("stabilizer", {}).get("estimator", "?")
        label = {
            "1": "Complementary — external XYZ is not fused",
            "2": "Kalman",
        }.get(str(value), "unknown")
        self.estimator_status.setText(f"Drone estimator: {value} ({label})")
        if self.cf.param.is_updated and now - self.last_param_read >= 1:
            self.last_param_read = now
            self.cf.param.request_param_update("stabilizer.estimator")
        if (
            hasattr(self.cf, "log")
            and self.cf.param.is_updated
            and self.diagnostic_log is None
            and now - self.last_diagnostic_attempt >= 5
        ):
            self.last_diagnostic_attempt = now
            try:
                self.start_diagnostics()
            except Exception as error:
                self.diagnostic_error = str(error)
        if self.diagnostic_sample is not None:
            timestamp, data = self.diagnostic_sample
            suffix = " (stale)" if now - timestamp > 1 else ""
            received = tuple(data[f"ext_pos.{axis}"] for axis in "XYZ")
            estimated = tuple(data[f"stateEstimate.{axis}"] for axis in "xyz")
            self.uplink_status.setText(
                ("Drone received XYZ: %.3f, %.3f, %.3f m" % received) + suffix
            )
            self.estimate_status.setText(
                ("Drone estimated XYZ: %.3f, %.3f, %.3f m" % estimated) + suffix
            )
        elif self.diagnostic_error:
            self.uplink_status.setText(f"Drone telemetry: {self.diagnostic_error}")

    def _tick(self):
        now = time.monotonic()
        connected = self.cf.is_connected()
        self.update_diagnostics(now, connected)
        if self.was_connected and not connected:
            self.stop_feed("Drone disconnected; select the marker and origin again.")
            self.tracker.clear()
            self.saved_origin = None
        self.was_connected = connected
        sample = self.sample()
        # NatNet publishes from another thread. Take the clock reading AFTER
        # the sample snapshot; a pre-diagnostics clock can precede this frame.
        now = time.monotonic()
        if self.client is not None:
            if (
                self.client.data_thread is not None
                and not self.client.data_thread.is_alive()
            ):
                self.stop_network()
                self.status.setText(
                    "NatNet receiver stopped; check terminal output."
                )
                return
            if sample is not None and now - self.preview_time >= 0.2:
                self.preview_time = now
                self.raw.setPlainText(
                    f"{len(sample[2])} raw marker(s)\n"
                    + "\n".join(
                        f"[{i}] {p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}"
                        for i, p in enumerate(sample[2][:200])
                    )
                    + (
                        "\nPreview limited to 200 markers"
                        if len(sample[2]) > 200
                        else ""
                    )
                )
            if sample is None or now - sample[0] > self.tracker.max_age:
                if self.tracker.origin is None:
                    self.status.setText(
                        "No fresh mocap frames. Check Motive and network mode."
                    )
        try:
            position = self.update_tracker()
        except TrackingError as error:
            self.stop_feed(str(error))
            return
        if position is not None:
            self.converted.setText("Crazyflie XYZ: %.3f, %.3f, %.3f m" % position)
        if self.initializing:
            if self.init_deadline and now > self.init_deadline:
                value = self.cf.param.values.get("stabilizer", {}).get(
                    "estimator", "?"
                )
                self.stop_feed(
                    "Estimator initialization timed out "
                    f"(reported estimator={value}). "
                    "Check Parameters → stabilizer → estimator; Kalman requires 2."
                )
                return
            values = self.cf.param.values
            if (
                self.init_deadline > 0
                and int(values.get("stabilizer", {}).get("estimator", 0)) == 2
                and all(
                    float(values.get("kalman", {}).get(key, "nan")) == 0
                    for key in ("initialX", "initialY", "initialZ", "initialYaw")
                )
            ):
                self.cf.param.set_value("kalman.resetEstimation", "1")
                self.reset_asserted = True
                self.init_deadline = 0
                generation = self.init_generation
                QTimer.singleShot(150, lambda: self.finish_reset(generation))
        if (
            position is not None
            and (self.feeding or self.initializing)
            and connected
        ):
            self.radio.position(position)
            self.sent += 1
            if self.feeding and now - self.status_time >= 1:
                self.status_time = now
                self.status.setText(
                    f"XYZ feed active; {self.sent} measurements submitted. "
                    "Compare with the drone's estimated XYZ."
                )

    def shutdown(self):
        self.timer.stop()
        self._save_settings()
        self.stop_network()
        if self.diagnostic_log is not None and self.cf.is_connected():
            self.radio.action("delete diagnostic log", self.diagnostic_log.delete)
        if self.velocity_log is not None and self.cf.is_connected():
            self.radio.action("delete velocity log", self.velocity_log.delete)
        self.velocity_log = None
        self.diagnostic_log = None
        self.radio.close()
