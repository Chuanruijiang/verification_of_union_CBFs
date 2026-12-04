"""Union-CBF velocity filters and linear barrier geometry for a diamond obstacle."""

import math
import time
from dataclasses import dataclass

from utils import velocity_projection as projection

DIAMOND_CENTER = (0.0, 2.0)
DIAMOND_RADIUS = 1.0  # Center-to-vertex distance, i.e. L1 radius, in meters.


def linear_barriers():
    """Shared exterior halfplanes for the configured diamond, in paper order.

    With center (0,2) and radius 1: h1=-x+y-3, h2=x+y-3,
    h3=x-y+1, h4=-x-y+1. Thus max(h_i)=|x|+|y-2|-1.
    The obstacle interior has max(h_i)<0; its boundary has max(h_i)=0.
    Return fresh immutable barriers for every filter; the plot uses the same
    DIAMOND_CENTER and DIAMOND_RADIUS. No additional clearance is inserted.
    """
    normals = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    return tuple(
        LinearBarrier(
            normal,
            -projection._dot(normal, DIAMOND_CENTER) - DIAMOND_RADIUS,
            f"h{i}",
        )
        for i, normal in enumerate(normals, start=1)
    )


@dataclass(frozen=True)
class LinearBarrier:
    normal: tuple
    offset: float
    name: str = "h"

    def __post_init__(self):
        object.__setattr__(
            self, "normal", projection._vector(self.normal, "barrier normal")
        )
        if not math.isfinite(self.offset) or math.hypot(*self.normal) == 0:
            raise ValueError("Barrier must be finite with a nonzero normal")

    def value(self, position):
        return projection._dot(self.normal, position) + self.offset


class _CBFFilter:
    def __init__(self, barriers=None, alpha=1.0):
        self.barriers = tuple(linear_barriers() if barriers is None else barriers)
        if not self.barriers or not all(
            isinstance(b, LinearBarrier) for b in self.barriers
        ):
            raise ValueError("Supply at least one LinearBarrier")
        self.alpha = projection._positive(alpha, "CBF alpha")
        self.last_diagnostics = {}

    def reset(self, position=None, now=None):
        self.last_diagnostics = {}

    def _values(self, position):
        return tuple(
            b.value(projection._vector(position, "position")) for b in self.barriers
        )

    def _solve(self, nominal, rows, max_speed):
        return projection._project_velocity(nominal, max_speed, rows)

    @staticmethod
    def _require_safe(value, description):
        if value < -projection._TOL:
            raise projection.CBFDomainError(
                f"Position is outside {description}; barrier value={value:.6g}"
            )


class SwitchingCBFFilter(_CBFFilter):
    """Paper switching CBF-QP, with methods switching_policy_1 and _2.

    Filter only the selected barrier, never intersect all four safe halfplanes.
    Indices are zero-based. Policy-I default thresholds are the speed-disk
    support plus (.01,.05), using the current tuned switching margins. Explicit
    eta values are absolute residual thresholds. Policy-II defaults (.05,.15)
    and alpha=1 come from the companion comparison code. The positive
    initial_hold=.02 s for Policy II is an implementation choice for
    the paper's unspecified initial tau; it is not a dwell after every switch.
    Policy I uses the actual speed-disk support without the selected CBF
    constraint in that maximization. Speed is supplied by the commander only.

    Initialization requires a safe selected region. Once initialized, retain
    the active barrier through measured boundary crossings and solve the same
    QP with its signed value: negative h requests a positive outward derivative.
    This permits feasible recovery commands; it does not guarantee hardware
    invariance in the presence of tracking errors or finite-time reentry.
    """

    def __init__(
        self,
        policy=1,
        eta_low=None,
        eta_high=None,
        initial_index=None,
        initial_hold=0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if policy not in (1, 2):
            raise ValueError("Switching policy must be 1 or 2")
        self.policy = policy
        # None in Policy I means derive residual thresholds from the input disk.
        self.eta_low = (0.1 if policy == 2 else None) if eta_low is None else eta_low
        self.eta_high = (
            (0.2 if policy == 2 else None) if eta_high is None else eta_high
        )
        for value in (self.eta_low, self.eta_high):
            if value is not None:
                projection._positive(value, "Switching threshold")
        if (
            self.eta_low is not None
            and self.eta_high is not None
            and self.eta_low >= self.eta_high
        ):
            raise ValueError("Require eta_low < eta_high")
        if initial_index is not None and (
            isinstance(initial_index, bool)
            or not isinstance(initial_index, int)
            or not 0 <= initial_index < len(self.barriers)
        ):
            raise ValueError("Invalid initial barrier index")
        self.initial_index = initial_index
        self.initial_hold = projection._positive(
            initial_hold, "Initial hold duration"
        )
        self.reset()

    def reset(self, position=None, now=None):
        super().reset()
        self.active_index = None
        self.switch_count = 0
        self.switch_history = []
        self.started_at = self.last_time = None
        if position is not None:
            self._initialize(self._values(position), self._time(now))

    @staticmethod
    def _time(now):
        now = time.monotonic() if now is None else now
        if not math.isfinite(now):
            raise ValueError("Invalid switching timestamp")
        return now

    def _initialize(self, values, now):
        safe = [i for i, value in enumerate(values) if value >= -projection._TOL]
        if not safe:
            raise projection.CBFDomainError(
                "Position is outside the union of linear CBFs"
            )
        index = safe[0] if self.initial_index is None else self.initial_index
        self._require_safe(values[index], "initial selected CBF region")
        self.active_index = index
        self.started_at = self.last_time = now

    @staticmethod
    def _support(normal, max_speed):
        return max_speed * math.hypot(*normal)

    def switching_policy_1(self, values, max_speed):
        """S1-1..3: overlap, low supremum margin, high interior margin."""
        p = self.active_index
        supports = tuple(self._support(b.normal, max_speed) for b in self.barriers)
        reference_support = max(supports)
        low = reference_support + 0.01 if self.eta_low is None else self.eta_low
        high = reference_support + 0.05 if self.eta_high is None else self.eta_high
        if low >= high:
            raise ValueError("Require eta_low < eta_high for the configured speed")
        margins = tuple(
            support + self.alpha * h for support, h in zip(supports, values)
        )
        if margins[p] <= low:
            for j in range(len(values)):
                # Supremum on the open input set is not attained: strict >
                # ensures existence of an interior u with residual >= high.
                if j != p and values[j] >= 0 and margins[j] > high + projection._TOL:
                    return j
        return p

    def switching_policy_2(self, values, max_speed):
        """For r=1: h_p<=eta_low, h_j>=eta_high, after initial tau."""
        p = self.active_index
        if (
            self.last_time - self.started_at >= self.initial_hold
            and values[p] <= self.eta_low
        ):
            for j, value in enumerate(values):
                if j != p and value >= self.eta_high:
                    return j
        return p

    def filter(self, position, nominal_velocity, *, max_speed, now=None):
        projection._positive(max_speed, "Maximum speed")
        values, now = self._values(position), self._time(now)
        if self.active_index is None:
            self._initialize(values, now)
        if now < self.last_time:
            raise ValueError("Switching time cannot run backwards")
        self.last_time = now
        old = self.active_index
        choose = (
            self.switching_policy_1 if self.policy == 1 else self.switching_policy_2
        )
        new = choose(values, max_speed)
        rows = [(self.barriers[new].normal, -self.alpha * values[new])]
        velocity = self._solve(nominal_velocity, rows, max_speed)
        if new != old:
            self.switch_count += 1
            self.switch_history.append((now, old, new))
            self.active_index = new
        self.last_diagnostics = {
            "filter": "switching",
            "policy": self.policy,
            "barrier_values": values,
            "active_index": new,
            "active_barrier_value": values[new],
            "outside_active_region": values[new] < 0,
            "cbf_residual": (
                projection._dot(self.barriers[new].normal, velocity)
                + self.alpha * values[new]
            ),
            "switch_count": self.switch_count,
        }
        return velocity


class ComposedCBFFilter(_CBFFilter):
    """Corrected log-sum-exp union approximation, k=5, b=log(N).

    h_comp = log(sum exp(k*h_i))/k - b/k; its gradient is the softmax
    weighted sum of normals. Stabilize the exponential evaluation numerically.
    Solve with signed h even outside the composed safe region; feasible
    negative values request outward motion instead of raising a domain error.
    """

    def __init__(self, smoothing=5.0, correction=None, **kwargs):
        super().__init__(**kwargs)
        self.smoothing = projection._positive(smoothing, "Composition smoothing")
        self.correction = (
            math.log(len(self.barriers)) if correction is None else correction
        )
        if not math.isfinite(self.correction) or self.correction < math.log(
            len(self.barriers)
        ):
            raise ValueError(
                "Composition correction must be >= log(number of barriers)"
            )

    def value_and_gradient(self, position):
        values = self._values(position)
        maximum = max(values)
        weights = tuple(math.exp(self.smoothing * (v - maximum)) for v in values)
        total = sum(weights)
        value = maximum + (math.log(total) - self.correction) / self.smoothing
        gradient = tuple(
            sum(w * b.normal[axis] for w, b in zip(weights, self.barriers)) / total
            for axis in (0, 1)
        )
        return value, gradient

    def filter(self, position, nominal_velocity, *, max_speed, now=None):
        value, gradient = self.value_and_gradient(position)
        velocity = self._solve(
            nominal_velocity, [(gradient, -self.alpha * value)], max_speed
        )
        self.last_diagnostics = {
            "filter": "composed",
            "value": value,
            "gradient": gradient,
            "outside_active_region": value < 0,
            "cbf_residual": projection._dot(gradient, velocity) + self.alpha * value,
        }
        return velocity


class BNCBFFilter(_CBFFilter):
    """Boolean nonsmooth max-CBF: enforce ALL exactly maximizing barriers.

    tie_tolerance=0 preserves the reference exact argmax rule. Positive values
    expand the active set, changing the controller; report them in comparisons.
    Keep signed barrier values in every active constraint, including outside
    the union. Conflicting recovery rows can still make the QP infeasible.
    """

    def __init__(self, tie_tolerance=0.0, **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
            raise ValueError("BNCBF tie tolerance must be finite and nonnegative")
        self.tie_tolerance = tie_tolerance

    def filter(self, position, nominal_velocity, *, max_speed, now=None):
        values = self._values(position)
        maximum = max(values)
        active = tuple(
            i
            for i, value in enumerate(values)
            if maximum - value <= self.tie_tolerance
        )
        rows = [(self.barriers[i].normal, -self.alpha * values[i]) for i in active]
        velocity = self._solve(nominal_velocity, rows, max_speed)
        self.last_diagnostics = {
            "filter": "bncbf",
            "barrier_values": values,
            "active_indices": active,
            "value": maximum,
            "outside_active_region": maximum < 0,
            "cbf_residual": min(
                projection._dot(normal, velocity) - rhs for normal, rhs in rows
            ),
            "tie_tolerance": self.tie_tolerance,
        }
        return velocity
