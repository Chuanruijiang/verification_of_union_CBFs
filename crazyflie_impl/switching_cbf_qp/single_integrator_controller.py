"""Combine nominal goal tracking with an optional CBF filter for xdot = u.

Four linear CBFs define the exterior of a diamond centered at (0, 2),
with a 1 m distance from center to each vertex: |x| + |y-2| >= 1.
All commanded horizontal velocities use the speed disk ||u|| <= max_speed.
VxVyCommander owns the only speed setting, default 0.5 m/s, for P, PI and
every CBF filter. Live controller settings are selected in
``mocap_client.flight_control``.

A sampled, quantized, velocity-tracked implementation does not inherit the
continuous-time ideal-model safety proof automatically. No radio side effects.
"""

import math
import time

from utils import velocity_projection as projection

from .cbf_filters import (
    BNCBFFilter,
    ComposedCBFFilter,
    SwitchingCBFFilter,
    _CBFFilter,
)
from .nominal_controllers import PGoalController


def quantize_position(x, y, resolution=None):
    """Round meters on the world-origin grid; None disables, .01 means 1 cm.

    Nearest rounding, ties to the even grid index. Goals and onboard feedback
    are not rounded. Call once and share the result across the entire policy.
    """
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("Invalid horizontal position")
    if resolution is None:
        return x, y
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Position resolution must be None or finite and positive")
    scaled = (x / resolution, y / resolution)
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("Position resolution is too small for this position")
    return tuple(round(v) * resolution for v in scaled)


class VxVyCommander:
    """Coordinate shared position preprocessing, nominal control, and a filter.

    command(x,y), set_goal(x,y), goal and max_speed remain the client interface.
    Supply a configured P/PI instance or its class (a fresh instance is created).
    The default is PGoalController, using that class's own gain defaults; None
    is invalid. Gains belong exclusively to the nominal controller. Pass an
    optional CBF filter instance separately; None means no safety filter.
    max_speed is the only horizontal speed setting, default 0.5 m/s. It is
    applied to plain P/PI or INSIDE the CBF optimization, with no clipping
    afterwards. Filters and the adapter have no independent speed limits.
    """

    def __init__(
        self,
        nominal_controller=PGoalController,
        cbf_filter=None,
        *,
        goal=(0.0, 5.0),
        max_speed=0.5,
        position_resolution=None,
    ):
        # None = full precision, .01 = 1 cm, .1 = 10 cm.
        quantize_position(0, 0, position_resolution)
        self.position_resolution = position_resolution
        self.max_speed = projection._positive(max_speed, "Maximum speed")
        if isinstance(nominal_controller, type) and issubclass(
            nominal_controller, PGoalController
        ):
            nominal_controller = nominal_controller()
        if not isinstance(nominal_controller, PGoalController):
            raise ValueError(
                "Supply a PGoalController or PIGoalController instance or class; "
                "None is invalid"
            )
        self.nominal_controller = nominal_controller
        if cbf_filter is not None and not isinstance(cbf_filter, _CBFFilter):
            raise ValueError("Invalid CBF filter")
        self.cbf_filter = cbf_filter
        self.last_raw_position = self.last_position = None
        self.last_nominal_velocity = self.last_velocity = None
        self.last_diagnostics = {}
        self._last_time = None
        self.goal = None
        self.set_goal(*goal)

    def reset(self):
        """Reset PI, switching state, and clock on goal/mode changes or abort."""
        self.nominal_controller.reset()
        if self.cbf_filter is not None:
            self.cbf_filter.reset()
        self._last_time = None
        self.last_nominal_velocity = self.last_velocity = None
        self.last_diagnostics = {}

    def set_goal(self, x, y):
        self.goal = projection._vector((x, y), "goal")
        self.reset()

    def command(self, x, y, *, dt=None, now=None):
        position = quantize_position(x, y, self.position_resolution)
        now = time.monotonic() if now is None else now
        if not math.isfinite(now):
            raise ValueError("Invalid controller timestamp")
        if self._last_time is not None and now < self._last_time:
            raise ValueError("Controller time cannot run backwards")
        elapsed = (
            (0.0 if self._last_time is None else now - self._last_time)
            if dt is None
            else dt
        )
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Controller timestep must be finite and nonnegative")
        try:
            nominal = projection._vector(
                self.nominal_controller.command(position, self.goal, elapsed),
                "nominal velocity",
            )
            if self.cbf_filter is None:
                velocity = projection._project_velocity(nominal, self.max_speed)
            else:
                velocity = self.cbf_filter.filter(
                    position, nominal, now=now, max_speed=self.max_speed
                )
            self.nominal_controller.feedback(velocity)
        except Exception:
            self.reset()
            raise
        self._last_time = now
        self.last_raw_position, self.last_position = (x, y), position
        self.last_nominal_velocity, self.last_velocity = nominal, velocity
        self.last_diagnostics = {
            "nominal_controller": type(self.nominal_controller).__name__,
            "nominal_velocity": nominal,
            "filter": (
                None if self.cbf_filter is None else self.cbf_filter.last_diagnostics
            ),
            "position_resolution": self.position_resolution,
        }
        return velocity


def example_commander(
    filter_name="switching",
    policy=1,
    initial_index=None,
    *,
    nominal_controller=PGoalController,
    position_resolution=None,
):
    """Offline experiment sharing the flight goal, diamond, and speed limit.

    Start at (0,0), use the default goal (0,5), and avoid the radius-1 diamond
    centered at (0,2). Automatic switching initialization selects a safe
    halfplane at the origin. Gains and thresholds belong to their classes.
    Pass filter_name=None (or "None") for P/PI alone. Goal and max_speed
    inherit VxVyCommander defaults; this factory opens no connection.
    """
    if filter_name == "switching":
        safety_filter = SwitchingCBFFilter(
            policy=policy, initial_index=initial_index
        )
    elif filter_name == "composed":
        safety_filter = ComposedCBFFilter()
    elif filter_name == "bncbf":
        safety_filter = BNCBFFilter()
    elif filter_name in (None, "None"):
        safety_filter = None
    else:
        raise ValueError(
            "Choose switching, composed, bncbf, or None for no CBF filter"
        )
    return VxVyCommander(
        nominal_controller=nominal_controller,
        cbf_filter=safety_filter,
        position_resolution=position_resolution,
    )
