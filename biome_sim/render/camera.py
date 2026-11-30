from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, cos, sin, tan


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: tuple[float, float, float]) -> float:
    return (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _norm(v)
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


@dataclass(frozen=True)
class CameraFrame:
    w: int
    h: int
    near: float
    f: float
    cam_pos: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    forward: tuple[float, float, float]

    def project(
        self, p: tuple[float, float, float]
    ) -> tuple[float, float, float] | None:
        d = _sub(p, self.cam_pos)
        cx = _dot(d, self.right)
        cy = _dot(d, self.up)
        cz = _dot(d, self.forward)

        if cz <= self.near:
            return None

        sx = (self.w * 0.5) + (cx * self.f) / cz
        sy = (self.h * 0.5) - (cy * self.f) / cz
        return (sx, sy, cz)


@dataclass
class OrbitCamera:
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.8
    pitch: float = 0.55
    distance: float = 140.0
    fov_deg: float = 60.0
    near: float = 0.5

    def position(self) -> tuple[float, float, float]:
        # Y-up orbit.
        x = self.target[0] + cos(self.yaw) * cos(self.pitch) * self.distance
        y = self.target[1] + sin(self.pitch) * self.distance
        z = self.target[2] + sin(self.yaw) * cos(self.pitch) * self.distance
        return (x, y, z)

    def project(
        self,
        p: tuple[float, float, float],
        viewport: tuple[int, int],
    ) -> tuple[float, float, float] | None:
        return self.frame(viewport).project(p)

    def frame(
        self,
        viewport: tuple[int, int],
        surface: Callable[[float, float], float] | None = None,
    ) -> CameraFrame:
        w, h = viewport
        target, cam_pos = self.target, self.position()
        if surface is not None:
            target, cam_pos = self._clear_terrain(cam_pos, surface)
        forward = _normalize(_sub(target, cam_pos))
        world_up = (0.0, 1.0, 0.0)
        right = _normalize(_cross(forward, world_up))
        up = _cross(right, forward)
        f = (h * 0.5) / tan((self.fov_deg * 0.5) * 3.141592653589793 / 180.0)
        return CameraFrame(
            w=w,
            h=h,
            near=self.near,
            f=f,
            cam_pos=cam_pos,
            right=right,
            up=up,
            forward=forward,
        )

    def _clear_terrain(
        self,
        eye: tuple[float, float, float],
        surface: Callable[[float, float], float],
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        tx, ty, tz = self.target
        target_y = max(ty, surface(tx, tz) + 0.27)
        target = tx, target_y, tz
        ex, ey, ez = eye
        ey += target_y - ty
        dx, dy, dz = ex - tx, ey - target_y, ez - tz
        samples = max(8, min(96, ceil(self.distance / 0.85)))
        lifted = ey
        blocked_at = None
        for step in range(1, samples + 1):
            fraction = step / samples
            x, y, z = tx + dx * fraction, target_y + dy * fraction, tz + dz * fraction
            margin = min(0.62, 0.21 + self.distance * fraction * 0.18)
            clearance = surface(x, z) + margin - y
            if clearance > 0:
                lifted = max(lifted, ey + clearance / fraction)
                if blocked_at is None:
                    blocked_at = step
        if blocked_at is not None and ey < -0.25 and lifted >= -0.13:
            # Keep a deliberate dive below the water by retracting toward its subject.
            fraction = max(0.055, (blocked_at - 1.2) / samples)
            return target, (
                tx + dx * fraction,
                target_y + dy * fraction,
                tz + dz * fraction,
            )
        return target, (ex, lifted, ez)
