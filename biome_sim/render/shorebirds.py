"""Visible flight, plumage, and landing poses for coastal bird colonies."""

from math import atan2, cos, hypot, sin

from biome_sim.birds import CoastalBirds, Flight
from biome_sim.render.mesh import Instance


def draw_coastal_birds(
    parts: dict[str, list[Instance]], life: CoastalBirds, time: float, elapsed: float
) -> None:
    ivory, slate, bill = (0.86, 0.86, 0.76), (0.20, 0.26, 0.29), (0.79, 0.52, 0.18)
    for colony in life.colonies:
        nx, ny, nz = colony.nest
        parts["rock"].append(
            Instance((nx, ny + 0.13, nz), (0.71, 0.23, 0.54), (0.40, 0.32, 0.20))
        )
        for i in range(7):
            angle = i * 0.90
            parts["rock"].append(
                Instance(
                    (nx + 0.58 * cos(angle), ny + 0.24, nz + 0.43 * sin(angle)),
                    (0.21, 0.076, 0.15),
                    (0.59, 0.47, 0.31),
                    angle,
                )
            )
        for bird in colony.birds:
            vx, vy, vz = bird.velocity
            x, y, z = (
                pos + vel * elapsed for pos, vel in zip(bird.position, bird.velocity)
            )
            y = max(y, life.terrain.surface_height(x, z) + 0.31)
            speed = hypot(vx, vz)
            yaw = atan2(vx, vz) if speed > 0.05 else bird.id * 2.4
            pitch = atan2(vy, max(0.65, speed)) * 0.83
            sy, cy = sin(yaw), cos(yaw)
            sp, cp = sin(pitch), cos(pitch)
            bank = bird.bank
            sb, cb = sin(bank), cos(bank)
            size = 0.54 + 0.46 * min(1, bird.age / 27)
            roost = bird.flight == Flight.ROOST
            diving = bird.flight == Flight.DIVE

            def part(
                shape,
                side,
                height,
                forward,
                scale,
                color,
                *,
                roll=0.0,
                pitch_offset=0.0,
            ):
                side, height = cb * side - sb * height, sb * side + cb * height
                height, forward = (
                    cp * height + sp * forward,
                    -sp * height + cp * forward,
                )
                px = x + size * (side * cy + forward * sy)
                pz = z + size * (-side * sy + forward * cy)
                py = y + size * height
                parts[shape].append(
                    Instance(
                        (px, py, pz),
                        tuple(axis * size for axis in scale),
                        color,
                        yaw,
                        pitch + pitch_offset,
                        roll=roll + bank,
                    )
                )

            part("body", 0, 0, -0.16, (0.21, 0.19, 0.57), ivory)
            part("rock", 0, 0.025, -0.61, (0.17, 0.064, 0.25), slate)
            part("body", 0, 0.12, 0.37, (0.145, 0.143, 0.185), ivory)
            part(
                "cone", 0, 0.072, 0.55, (0.066, 0.137, 0.053), bill, pitch_offset=-1.57
            )
            for side in (-1, 1):
                part("rock", side * 0.133, 0.19, 0.42, (0.039, 0.031, 0.033), slate)
                if roost:
                    part(
                        "body",
                        side * 0.17,
                        0.03,
                        -0.12,
                        (0.079, 0.13, 0.39),
                        slate,
                        roll=side * 0.37,
                    )
                    part("rock", side * 0.10, -0.18, 0.10, (0.063, 0.044, 0.12), bill)
                else:
                    if bird.gliding:
                        stroke = 0.08 * sin(time * 2.1 + bird.id * 1.91)
                        amplitude = 1.0
                    else:
                        frequency = 7.8 if bird.flight != Flight.PATROL else 5.2
                        stroke = sin(time * frequency + bird.id * 1.91)
                        amplitude = 0.26 if diving else 0.56
                    wing = "wing_left" if side < 0 else "wing_right"
                    part(
                        wing,
                        side * 0.15,
                        0.035,
                        -0.08,
                        ((0.40 if diving else 1.0), 1, 0.93),
                        slate,
                        roll=side * stroke * amplitude,
                    )
                    part(
                        wing,
                        side * 0.14,
                        0.055,
                        -0.07,
                        ((0.22 if diving else 0.56), 1, 0.75),
                        ivory,
                        roll=side * stroke * amplitude,
                    )
            if bird.carrying:
                part(
                    "rock",
                    0,
                    -0.032,
                    0.69,
                    (0.095, 0.069, 0.20),
                    (0.31, 0.62, 0.65),
                    pitch_offset=0.31,
                )
    for sx, sz, st in life.splashes:
        age = time - st
        if not 0.0 <= age < 1.8:
            continue
        fade = 1.0 - age / 1.8
        radius = 0.28 + age * 1.35
        for i in range(10):
            angle = i * (6.283185 / 10.0)
            parts["body"].append(
                Instance(
                    (sx + radius * cos(angle), 0.05, sz + radius * sin(angle)),
                    (0.11 * fade, 0.045 * fade, 0.17 * fade),
                    (0.76, 0.90, 0.94),
                    angle,
                )
            )
        if age < 0.75:
            arc_y = max(0.05, 0.52 * age - 0.65 * age * age)
            for j in range(4):
                a = j * 1.5708 + st * 2.1
                r = 0.22 + age * 1.65
                parts["body"].append(
                    Instance(
                        (sx + r * cos(a), 0.08 + arc_y, sz + r * sin(a)),
                        (0.065, 0.065, 0.065),
                        (0.86, 0.94, 0.97),
                    )
                )
