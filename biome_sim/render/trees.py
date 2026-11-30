"""Broadleaf tree branches and crown clusters."""

from math import atan2, cos, hypot, sin, tau

from biome_sim.render.mesh import Instance


def broadleaf_tree(
    parts: dict[str, list[Instance]],
    x: float,
    y: float,
    z: float,
    size: float,
    angle: float,
    tint: float,
) -> None:
    bark = (0.30, 0.25, 0.17)
    leaves = (0.235 * tint, 0.40 * tint, 0.155 * tint)
    parts["trunk"].append(
        Instance(
            (x, y + size * 1.51, z),
            (0.24 * size, 1.62 * size, 0.22 * size),
            bark,
            angle,
        )
    )
    parts["broadleaf"].append(
        Instance(
            (x, y + size * 3.22, z),
            (1.15 * size, 0.83 * size, 1.03 * size),
            leaves,
            angle,
        )
    )
    for i in range(3):
        yaw = angle + i * tau / 3
        reach = size * (0.88 + 0.14 * i)
        dx, dz = reach * sin(yaw), reach * cos(yaw)
        base_y = y + size * (1.76 + i * 0.16)
        tip_y = y + size * (2.68 + 0.29 * (i % 2))
        rise = tip_y - base_y
        parts["trunk"].append(
            Instance(
                (x + dx * 0.5, (base_y + tip_y) * 0.5, z + dz * 0.5),
                (0.126 * size, hypot(reach, rise) * 0.52, 0.117 * size),
                bark,
                yaw,
                atan2(-reach, rise),
            )
        )
        color = tuple(channel * (0.87 + i * 0.105) for channel in leaves)
        parts["broadleaf"].append(
            Instance(
                (x + dx, tip_y + 0.25 * size, z + dz),
                (size * (0.87 + 0.065 * i), 0.69 * size, 0.83 * size),
                color,
                yaw,
            )
        )
