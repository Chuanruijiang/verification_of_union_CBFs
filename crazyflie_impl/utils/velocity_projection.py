"""Numerical helpers and shared exceptions for planar velocity control.

Independent of controller state, GUI, and radio connections.
"""

import math

_TOL = 1e-9


class CBFInfeasibleError(ValueError):
    """No admissible command exists; never silently return an unsafe fallback."""


class CBFDomainError(ValueError):
    """State is outside the selected filter's certified position region."""


def _vector(values, name="vector"):
    values = tuple(values)
    if len(values) != 2 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain two finite values")
    return values


def _positive(value, name):
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _input_polygon(radius, constraints=()):
    """Clip a computational square enclosing the speed disk by CBF halfplanes."""
    m = radius
    polygon = [(-m, -m), (m, -m), (m, m), (-m, m)]
    for normal, rhs in constraints:
        clipped = []
        for start, end in zip(polygon, polygon[1:] + polygon[:1]):
            ds, de = _dot(normal, start) - rhs, _dot(normal, end) - rhs
            inside_s, inside_e = ds >= -_TOL, de >= -_TOL
            if inside_s != inside_e:
                fraction = ds / (ds - de)
                clipped.append(
                    tuple(a + fraction * (b - a) for a, b in zip(start, end))
                )
            if inside_e:
                clipped.append(end)
        polygon = clipped
        if not polygon:
            raise CBFInfeasibleError(
                "CBF constraints and speed bounds have empty intersection"
            )
    return polygon


def _boundary_candidates(polygon, target, radius):
    """Candidates for exact 2D projection onto CBF halfplanes and speed disk.

    Include polygon vertices, projections on edges, edge/circle intersections,
    and the radial circle projection. This solves the intersection jointly;
    projecting sequentially onto the polygon and disk would be incorrect.
    """
    candidates = list(polygon)
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        direction = tuple(b - a for a, b in zip(start, end))
        length2 = _dot(direction, direction)
        if length2 <= 1e-24:
            continue
        offset = tuple(a - b for a, b in zip(target, start))
        fraction = max(0.0, min(1.0, _dot(offset, direction) / length2))
        candidates.append(tuple(a + fraction * d for a, d in zip(start, direction)))
        linear = 2 * _dot(start, direction)
        constant = _dot(start, start) - radius * radius
        discriminant = linear * linear - 4 * length2 * constant
        if discriminant >= -1e-12:
            root = math.sqrt(max(0.0, discriminant))
            for fraction in (
                (-linear - root) / (2 * length2),
                (-linear + root) / (2 * length2),
            ):
                if 0 <= fraction <= 1:
                    candidates.append(
                        tuple(a + fraction * d for a, d in zip(start, direction))
                    )
    if math.hypot(*target) > 0:
        scale = radius / math.hypot(*target)
        candidates.append(tuple(v * scale for v in target))
    return candidates


def _project_velocity(nominal, max_speed, constraints=()):
    """Solve min .5||u-nominal||^2 with a speed disk and CBF halfplanes.

    The polygon is a computational bound enclosing the disk; there is no
    separate componentwise velocity limit. The disk and CBF constraints are
    solved jointly, so no final clipping can invalidate the CBF inequalities.
    """
    nominal = _vector(nominal, "nominal velocity")
    max_speed = _positive(max_speed, "Maximum speed")
    constraints = tuple(constraints)

    def feasible(u):
        return math.hypot(*u) <= max_speed + _TOL and all(
            _dot(a, u) >= b - _TOL for a, b in constraints
        )

    length = math.hypot(*nominal)
    scale = min(1.0, max_speed / length) if length else 1.0
    radial = tuple(v * scale for v in nominal)
    if feasible(radial):
        return radial
    polygon = _input_polygon(max_speed, constraints)
    candidates = [
        p for p in _boundary_candidates(polygon, nominal, max_speed) if feasible(p)
    ]
    if not candidates:
        raise CBFInfeasibleError(
            "No velocity satisfies the CBF and configured speed limit"
        )
    return min(
        candidates, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, nominal))
    )
