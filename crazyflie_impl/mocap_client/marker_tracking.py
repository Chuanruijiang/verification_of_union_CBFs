"""Position-only mocap conversion and conservative single-point tracking."""

import math


class TrackingError(ValueError):
    pass


def z_up(point, origin):
    """Motive meters, Y-up -> right-handed Crazyflie X,-Z,Y; local origin."""
    x, y, z = (a - b for a, b in zip(point, origin))
    return x, -z, y


def valid_point(point):
    return len(point) == 3 and all(math.isfinite(v) for v in point)


class MarkerTracker:
    max_age = 0.2
    speed_limit = 2.0
    margin = 0.03
    ambiguity_margin = 0.02

    def __init__(self):
        self.last_failure = None
        self.clear()

    def clear(self):
        self.origin = None
        self.position = None
        self.timestamp = None
        self.frame = None

    def capture(self, sample, index, now):
        if sample is None or not 0 <= now - sample[0] <= self.max_age:
            raise TrackingError("No fresh mocap frame")
        timestamp, frame, points = sample
        if not 0 <= index < len(points) or not valid_point(points[index]):
            raise TrackingError("Select a valid marker index")
        point = tuple(points[index])
        if any(
            i != index
            and valid_point(other)
            and math.dist(point, other) < self.ambiguity_margin
            for i, other in enumerate(points)
        ):
            raise TrackingError("Selected marker is too close to another marker")
        self.origin = self.position = point
        self.last_failure = None
        self.timestamp, self.frame = timestamp, frame
        return (0.0, 0.0, 0.0)

    def update(self, sample, now):
        if self.origin is None:
            return None
        try:
            if sample is None or not 0 <= now - sample[0] <= self.max_age:
                age = (
                    "no frame"
                    if sample is None
                    else f"{(now - sample[0]) * 1000:.0f} ms old"
                )
                raise TrackingError(
                    f"Tracking stale ({age}; limit 200 ms); "
                    "reselect or resume at rest"
                )
            timestamp, frame, points = sample
            if timestamp <= self.timestamp or frame == self.frame:
                return None
            dt = timestamp - self.timestamp
            if dt > self.max_age:
                raise TrackingError(
                    f"Tracking gap ({dt * 1000:.0f} ms; limit 200 ms); "
                    "reselect or resume at rest"
                )
            gate = self.margin + self.speed_limit * dt
            matches = sorted(
                (math.dist(self.position, point), tuple(point))
                for point in points
                if valid_point(point)
            )
            if not matches or matches[0][0] > gate:
                raise TrackingError("Marker missing or moved too far; select again")
            if (
                len(matches) > 1
                and matches[1][0] <= gate
                and matches[1][0] - matches[0][0] < self.ambiguity_margin
            ):
                raise TrackingError("Ambiguous marker match; select again")
            self.position = matches[0][1]
            self.timestamp, self.frame = timestamp, frame
            return z_up(self.position, self.origin)
        except TrackingError as error:
            self.last_failure = {
                "reason": str(error),
                "last_position": self.position,
                "previous_frame": self.frame,
                "previous_timestamp": self.timestamp,
                "failed_frame": None if sample is None else sample[1],
                "failed_timestamp": None if sample is None else sample[0],
                "marker_count": 0 if sample is None else len(sample[2]),
                "points_first_10": [] if sample is None else sample[2][:10],
            }
            self.clear()
            raise

    def resume_at_rest(self, sample, index, now, origin):
        """Explicitly select a nearby grounded marker without redefining
        the frame.
        """
        if origin is None or not valid_point(origin):
            raise TrackingError(
                "No saved origin; select the marker and initialize first"
            )
        try:
            self.capture(sample, index, now)
            if math.dist(self.position, origin) > 0.1:
                raise TrackingError(
                    "Return the drone within 10 cm of its original resting point"
                )
            self.origin = tuple(origin)
            return z_up(self.position, self.origin)
        except TrackingError:
            self.clear()
            raise

    def update_batch(self, samples, now):
        """Check every buffered frame; only return the newest fresh position."""
        if self.origin is None or not samples:
            return None
        if not 0 <= now - samples[-1][0] <= self.max_age:
            self.clear()
            raise TrackingError(
                "Buffered mocap frames are stale; reselect or resume at rest"
            )
        latest = None
        for sample in samples:
            position = self.update(sample, sample[0])
            if position is not None:
                latest = position
        return latest
