"""Proportional and proportional-integral goal tracking for planar velocity
control.
"""

import math

from utils import velocity_projection as projection


class PGoalController:
    """Nominal unsaturated goal-seeking velocity. Paper reference gain is 1/s."""

    def __init__(self, kp=1.0):
        self.kp = projection._positive(kp, "P gain")

    def reset(self):
        pass

    def command(self, position, goal, dt=0.0):
        position, goal = projection._vector(
            position, "position"
        ), projection._vector(goal, "goal")
        return tuple(self.kp * (g - p) for p, g in zip(position, goal))

    def feedback(self, applied_velocity):
        pass


class PIGoalController(PGoalController):
    """PI extension (not specified in the papers), with bounded integral.

    After command(), call feedback() with the final saturated/filtered velocity.
    Conditional anti-windup rolls back integration when it drives further into
    rejected motion. This conservative vector test can also freeze tangential
    integration. dt is explicit and bounded; a long gap requires reset().
    """

    def __init__(self, kp=1.0, ki=0.1, integral_limit=1.0, max_dt=0.2):
        super().__init__(kp)
        self.ki = projection._positive(ki, "I gain")
        self.integral_limit = projection._positive(integral_limit, "Integral limit")
        self.max_dt = projection._positive(max_dt, "Maximum PI timestep")
        self.reset()

    def reset(self):
        self.integral = (0.0, 0.0)
        self._previous_integral = self.integral
        self._error = self._nominal = None

    def command(self, position, goal, dt=0.0):
        proportional = super().command(position, goal)
        if not math.isfinite(dt) or not 0 <= dt <= self.max_dt:
            raise ValueError(
                "PI timestep must be nonnegative and <= max_dt; reset after gaps"
            )
        self._error = tuple(v / self.kp for v in proportional)
        self._previous_integral = self.integral
        bound = self.integral_limit
        self.integral = tuple(
            max(-bound, min(bound, old + dt * error))
            for old, error in zip(self.integral, self._error)
        )
        self._nominal = tuple(
            p + self.ki * i for p, i in zip(proportional, self.integral)
        )
        return self._nominal

    def feedback(self, applied_velocity):
        applied = projection._vector(applied_velocity, "applied velocity")
        if self._nominal is not None:
            rejected = tuple(a - b for a, b in zip(self._nominal, applied))
            if projection._dot(self._error, rejected) > projection._TOL:
                self.integral = self._previous_integral
