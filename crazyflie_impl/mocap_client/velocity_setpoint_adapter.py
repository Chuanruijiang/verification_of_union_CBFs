"""Convert world-frame horizontal velocities to Crazyflie velocity setpoints.

Pure controller: no radio, connection, or motor side effects. Angles are degrees.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AdapterConfig:
    altitude_kp: float = 1.0  # 1/s
    yaw_kp: float = 1.0  # 1/s
    max_vertical_speed: float = 0.15  # m/s
    max_yaw_rate: float = 30.0  # deg/s


class VelocityAdapter:
    def __init__(self, config=None):
        self.config = config or AdapterConfig()
        if not all(math.isfinite(v) and v > 0 for v in vars(self.config).values()):
            raise ValueError("Adapter gains and limits must be finite and positive")
        self.reset()

    def reset(self):
        self.altitude = self.heading = None

    def capture_hover(self, altitude, heading):
        if not all(math.isfinite(v) for v in (altitude, heading)):
            raise ValueError("Invalid hover references")
        self.altitude, self.heading = altitude, heading

    def command(self, vx, vy, altitude, heading):
        if self.altitude is None:
            raise ValueError("Capture hover references before velocity control")
        if not all(math.isfinite(v) for v in (vx, vy, altitude, heading)):
            raise ValueError("Invalid velocity-controller feedback or command")
        c = self.config
        # VxVyCommander owns the horizontal speed constraint; pass XY unchanged.
        vz = max(
            -c.max_vertical_speed,
            min(c.max_vertical_speed, c.altitude_kp * (self.altitude - altitude)),
        )
        error = (self.heading - heading + 180.0) % 360.0 - 180.0
        yawrate = max(-c.max_yaw_rate, min(c.max_yaw_rate, c.yaw_kp * error))
        return vx, vy, vz, yawrate
