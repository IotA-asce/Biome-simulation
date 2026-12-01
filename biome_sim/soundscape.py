"""Original procedural audio for the observer view."""

from __future__ import annotations

from array import array
from math import exp, hypot, sin, tau

import pygame

from biome_sim.birds import Flight
from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell
from biome_sim.life import Action, LifeSimulation, Species
from biome_sim.raptors import RaptorFlight
from biome_sim.weather import SEASON_LENGTH, daylight, lightning_intensity


def pcm(sound: str, rate: int, channels: int) -> bytes:
    durations = {
        "wind": 5.0,
        "rain": 4.0,
        "hive": 2.0,
        "river": 3.0,
        "surf": 6.0,
        "crickets": 3.0,
        "footstep": 0.16,
        "frog": 0.61,
        "thump": 0.28,
        "hawk": 0.68,
        "wolf": 1.25,
        "seabird": 0.42,
        "thunder": 2.2,
        "songbird": 0.56,
    }
    seed = {
        "wind": 201,
        "rain": 415,
        "hive": 331,
        "river": 643,
        "surf": 719,
        "crickets": 823,
        "footstep": 42,
        "frog": 752,
        "thump": 983,
        "hawk": 619,
        "wolf": 887,
        "seabird": 521,
        "thunder": 773,
        "songbird": 911,
    }[sound]
    rng = Mulberry32(seed)
    samples: list[float] = []
    slow = fast = 0.0
    fade = (
        0
        if sound
        in ("footstep", "frog", "thump", "hawk", "wolf", "seabird", "thunder", "songbird")
        else round(0.16 * rate)
    )
    length = round(durations[sound] * rate)
    for index in range(length + fade):
        noise = 2 * rng.random() - 1
        t = index / rate
        slow += (noise - slow) * 0.008
        fast += (noise - fast) * 0.074
        if sound == "wind":
            value = 0.55 * (fast - slow) + 0.31 * slow
            value *= 0.77 + 0.23 * sin(tau * t * 0.42)
        elif sound == "rain":
            value = 0.22 * (noise - slow) + 0.12 * fast
        elif sound == "hive":
            value = (
                0.15 * sin(tau * 171 * t + 0.40 * sin(tau * 4 * t))
                + 0.045 * sin(tau * 237 * t)
            ) * (0.68 + 0.32 * sin(tau * 5 * t))
        elif sound == "river":
            value = ((fast - slow) * 0.44 + 0.16 * slow) * (
                0.74 + 0.16 * sin(tau * t * 1.15) + 0.10 * sin(tau * t * 2.7)
            )
        elif sound == "frog":
            pulse = t % 0.235
            amp = min(1.0, pulse * 65, max(0.0, (0.157 - pulse) * 14))
            amp *= max(0.0, min(1.0, (0.603 - t) * 38))
            phase = tau * (105 * pulse + 151 * pulse * pulse)
            value = (
                amp
                * (
                    0.26 * sin(phase + 0.46 * sin(tau * 31 * pulse))
                    + 0.12 * sin(phase * 2.0)
                    + 0.12 * fast
                )
                * (1 - t * 0.46)
            )
        elif sound == "thump":
            hit = t if t < 0.11 else t - 0.11
            fade_hit = min(1.0, hit * 560) * max(0.0, min(1.0, (0.16 - hit) * 50))
            value = (
                (0.43 * fast + 0.34 * sin(tau * (83 * hit - 79 * hit**2)))
                * exp(-hit * 41)
                * fade_hit
            )
        elif sound == "hawk":
            env = min(1.0, t * 28.0) * max(0.0, min(1.0, (0.68 - t) * 7.5)) * exp(-t * 2.1)
            pitch = 2050.0 - 920.0 * (t / 0.68) ** 0.72 + 55.0 * sin(tau * 18.0 * t)
            value = (
                0.34 * sin(tau * pitch * t)
                + 0.14 * sin(tau * pitch * 1.98 * t)
                + 0.09 * fast
            ) * env
        elif sound == "wolf":
            env = min(1.0, t * 4.5) * max(0.0, min(1.0, (1.25 - t) * 3.4))
            arch = 240.0 + 165.0 * sin(3.14159 * min(1.0, t / 1.15)) ** 0.8
            value = (
                0.36 * sin(tau * arch * t)
                + 0.15 * sin(tau * arch * 2.01 * t)
                + 0.06 * sin(tau * arch * 3.0 * t)
                + 0.04 * slow
            ) * env
        elif sound == "seabird":
            note = t if t < 0.19 else t - 0.21
            if note < 0.0 or note > 0.19:
                value = 0.0
            else:
                env = min(1.0, note * 42.0) * max(0.0, min(1.0, (0.19 - note) * 14.0))
                freq = 1760.0 + 360.0 * sin(3.14159 * note / 0.19)
                value = (0.31 * sin(tau * freq * note) + 0.11 * sin(tau * freq * 2.0 * note)) * env
        elif sound == "thunder":
            crack = exp(-t * 14.0) * 0.42 * fast
            rumble = (
                0.36 * slow
                + 0.22 * sin(tau * 52.0 * t + 0.4 * sin(tau * 4.5 * t))
                + 0.12 * sin(tau * 69.0 * t)
            ) * (0.78 + 0.22 * sin(tau * 3.1 * t))
            env = min(1.0, t * 24.0) * max(0.0, min(1.0, (2.2 - t) * 2.8)) * exp(-t * 1.45)
            value = (crack + rumble) * env
        elif sound == "surf":
            swell = 0.42 + 0.58 * (0.5 + 0.5 * sin(tau * t / 6.0)) ** 1.6
            value = ((fast - slow) * 0.34 + slow * 0.24) * swell
        elif sound == "crickets":
            chirp = max(0.0, sin(tau * t * 3.0)) ** 2 * (0.5 + 0.5 * sin(tau * t * 28.0))
            value = (0.14 * sin(tau * 4120.0 * t) + 0.08 * sin(tau * 4380.0 * t)) * chirp
        elif sound == "songbird":
            if t <= 0.22:
                env = min(1.0, t * 36.0) * max(0.0, min(1.0, (0.22 - t) * 28.0))
                freq = 2150.0 + 700.0 * (t / 0.22)
                value = (
                    0.24 * sin(tau * freq * t) + 0.07 * sin(tau * freq * 2.0 * t)
                ) * env
            elif 0.26 <= t <= 0.52:
                n2 = t - 0.26
                env = min(1.0, n2 * 36.0) * max(0.0, min(1.0, (0.26 - n2) * 24.0))
                freq = 2600.0 + 380.0 * sin(tau * 14.0 * n2)
                value = (
                    0.22 * sin(tau * freq * n2) + 0.06 * sin(tau * freq * 2.0 * n2)
                ) * env
            else:
                value = 0.0
        else:
            value = (0.42 * fast + 0.26 * sin(tau * 96 * t)) * exp(-t * 35)
            value *= min(1.0, t * 480) * max(0.0, min(1.0, (0.16 - t) * 55))
        samples.append(value)
    if fade:
        for i in range(fade):
            portion = i / fade
            samples[i] = samples[length + i] * (1 - portion) + samples[i] * portion
    audio = array("h")
    for value in samples[:length]:
        frame = max(-32767, min(32767, round(22000 * value)))
        audio.extend((frame,) * channels)
    return audio.tobytes()


class Soundscape:
    def __init__(self, *, enabled: bool = True):
        self.enabled = enabled
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.channels: dict[str, pygame.mixer.Channel] = {}
        self._previous: tuple[int, Cell, int] | None = None
        self._last_call: tuple[Cell, int] | None = None
        self._last_thump_tick = -1
        self._cue_times: dict[str, float] = {}
        if not enabled:
            return
        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            rate, sample_format, channels = pygame.mixer.get_init()
            if sample_format != -16:
                return
            one_shots = (
                "footstep",
                "frog",
                "thump",
                "hawk",
                "wolf",
                "seabird",
                "thunder",
                "songbird",
            )
            for label in ("wind", "rain", "hive", "river", "surf", "crickets", *one_shots):
                self.sounds[label] = pygame.mixer.Sound(
                    buffer=pcm(label, rate, channels)
                )
            if pygame.mixer.get_num_channels() < len(self.sounds):
                pygame.mixer.set_num_channels(len(self.sounds))
            for index, label in enumerate(self.sounds):
                channel = pygame.mixer.Channel(index)
                self.channels[label] = channel
                if label not in one_shots:
                    channel.play(self.sounds[label], loops=-1)
                channel.set_volume(0)
        except pygame.error:
            for channel in self.channels.values():
                channel.stop()
            self.channels.clear()
            self.sounds.clear()

    def toggle(self) -> None:
        self.enabled = not self.enabled

    def update(
        self,
        sim: LifeSimulation,
        eye: tuple[float, float, float],
        selected: int | None,
        *,
        following: bool,
        paused: bool,
        speed: int,
    ) -> None:
        if not self.channels:
            return
        if paused or not self.enabled:
            for channel in self.channels.values():
                channel.set_volume(0)
            self._previous = None
            return
        rain = sim.weather.rain
        above_water = 1.0 if eye[1] >= 0 else 0.18
        self.channels["wind"].set_volume(
            above_water * (0.045 + 0.085 * rain + 0.04 * sim.weather.dry)
        )
        self.channels["rain"].set_volume(above_water * 0.22 * rain)
        workable = daylight(sim.time) >= 0.25 and rain < 0.33
        proximity = 0.0
        if workable:
            active_hives = {
                bee.home
                for bee in sim.pollination.workers.values()
                if bee.cell != bee.home or bee.destination is not None
            }
            for hive in active_hives:
                x, z = sim.habitat.position(hive)
                y = sim.habitat.land[hive].elevation + 0.9
                proximity = max(
                    proximity, 1.0 - hypot(x - eye[0], y - eye[1], z - eye[2]) / 15.0
                )
        self.channels["hive"].set_volume(0.07 * proximity)
        river_prox = 0.0
        if sim.habitat.freshwater and sim.habitat.step > 0:
            origin = sim.habitat.origin
            hstep = sim.habitat.step
            cx = round((eye[0] - origin) / hstep)
            cz = round((eye[2] - origin) / hstep)
            min_river_dist = 16.0
            for dx in range(-4, 5):
                for dz in range(-4, 5):
                    cell = (cx + dx, cz + dz)
                    if cell in sim.habitat.freshwater:
                        rx, rz = sim.habitat.position(cell)
                        ry = sim.habitat.land[cell].elevation
                        d = hypot(rx - eye[0], ry - eye[1], rz - eye[2])
                        if d < min_river_dist:
                            min_river_dist = d
            river_prox = max(0.0, 1.0 - min_river_dist / 16.0)
        self.channels["river"].set_volume(above_water * 0.14 * river_prox)
        frost = max(0.0, -sin(tau * sim.time / SEASON_LENGTH) - 0.58) / 0.42
        light = daylight(sim.time)
        coastal = 0.0
        if sim.habitat.step > 0:
            origin = sim.habitat.origin
            hstep = sim.habitat.step
            cx = round((eye[0] - origin) / hstep)
            cz = round((eye[2] - origin) / hstep)
            ground = sim.habitat.land.get((cx, cz))
            if ground is None or ground.elevation <= 3.5 or any(
                (cx + dx, cz + dz) not in sim.habitat.land
                for dx in range(-3, 4)
                for dz in range(-3, 4)
            ):
                coastal = 1.0
        if coastal == 0.0 and eye[1] < 10.0:
            coastal = 0.25
        alt_surf = max(0.0, 1.0 - max(0.0, eye[1]) / 36.0)
        self.channels["surf"].set_volume(
            0.13 * alt_surf * coastal * (0.35 if eye[1] < 0 else (0.75 + 0.25 * rain))
        )
        if eye[1] >= 0 and light < 0.35 and rain < 0.28 and frost < 0.15 and speed <= 4:
            night_w = max(0.0, (0.35 - light) / 0.35)
            alt_crick = max(0.0, 1.0 - max(0.0, eye[1]) / 26.0)
            self.channels["crickets"].set_volume(
                0.09 * night_w * alt_crick * (1.0 - rain / 0.28)
            )
        else:
            self.channels["crickets"].set_volume(0.0)
        self._frog_calls(sim, eye, speed)
        self._rabbit_alarm(sim, eye, speed)
        self._wildlife_calls(sim, eye, speed)
        animal = sim.animals.get(selected) if following and speed <= 4 else None
        if animal is None or animal.sheltered:
            self._previous = None
            return
        now = (animal.id, animal.cell, int(animal.distance_traveled / 0.68))
        previous = self._previous
        self._previous = now
        if previous is None or previous[0] != now[0]:
            return
        index = 1 if animal.species == Species.RABBIT else 2
        feet = self.channels["footstep"]
        if previous[index] != now[index] and not feet.get_busy():
            feet.play(self.sounds["footstep"])
            feet.set_volume(0.16 if animal.species == Species.RABBIT else 0.12)

    def _frog_calls(
        self, sim: LifeSimulation, eye: tuple[float, float, float], speed: int
    ) -> None:
        if speed > 4 or eye[1] < 0:
            return
        if daylight(sim.time) > 0.64 and sim.weather.rain < 0.24:
            return
        closest = None
        proximity = 0.0
        for cell, site in sim.wetlands.sites.items():
            if not any(
                not f.female and f.age >= 30 and not f.sheltered for f in site.frogs
            ):
                continue
            x, z = site.center
            y = sim.pools.basins[cell].floor
            gain = 1 - hypot(x - eye[0], y - eye[1], z - eye[2]) / 19
            if gain > proximity:
                proximity, closest = gain, cell
        if closest is None:
            return
        now = closest, int((sim.time + closest[0] * 0.19 + closest[1] * 0.11) / 7)
        call = self.channels["frog"]
        if now != self._last_call and not call.get_busy():
            self._last_call = now
            call.set_volume(0.25 * proximity)
            call.play(self.sounds["frog"])

    def _rabbit_alarm(
        self, sim: LifeSimulation, eye: tuple[float, float, float], speed: int
    ) -> None:
        if speed > 4 or eye[1] < 0:
            return
        if self._last_thump_tick > sim.ticks:
            self._last_thump_tick = -1
        nearest = (0.0, -1)
        for cell, signal in sim.thumps.items():
            if signal.tick <= self._last_thump_tick or sim.ticks - signal.tick > 5:
                continue
            x, z = sim.habitat.position(cell)
            y = sim.habitat.land[cell].elevation
            gain = 1 - hypot(x - eye[0], y - eye[1], z - eye[2]) / 16.0
            nearest = max(nearest, (gain, signal.tick))
        if nearest[0] > 0:
            channel = self.channels["thump"]
            if not channel.get_busy():
                self._last_thump_tick = nearest[1]
                channel.set_volume(0.30 * nearest[0])
                channel.play(self.sounds["thump"])

    def _play_cooldown_cue(
        self, label: str, sim_time: float, cooldown: float, volume: float
    ) -> None:
        if volume <= 0:
            return
        channel = self.channels.get(label)
        if channel is None or channel.get_busy():
            return
        last = self._cue_times.get(label, -1e9)
        if sim_time < last:
            last = -1e9
        if sim_time - last < cooldown:
            return
        self._cue_times[label] = sim_time
        channel.set_volume(volume)
        channel.play(self.sounds[label])

    def _wildlife_calls(
        self, sim: LifeSimulation, eye: tuple[float, float, float], speed: int
    ) -> None:
        if speed > 4 or eye[1] < 0:
            return
        if sim.hawks is not None:
            best = 0.0
            for hawk in sim.hawks.hawks:
                if hawk.flight == RaptorFlight.STOOP:
                    hx, hy, hz = hawk.position
                    best = max(
                        best, 1.0 - hypot(hx - eye[0], hy - eye[1], hz - eye[2]) / 42.0
                    )
            self._play_cooldown_cue("hawk", sim.time, 5.5, 0.24 * best)

        if sim.coastal is not None:
            best = 0.0
            for colony in sim.coastal.colonies:
                for bird in colony.birds:
                    if bird.flight == Flight.DIVE:
                        bx, by, bz = bird.position
                        best = max(
                            best,
                            0.19 * (1.0 - hypot(bx - eye[0], by - eye[1], bz - eye[2]) / 38.0),
                        )
                    elif bird.flight == Flight.MIGRATE:
                        bx, by, bz = bird.position
                        best = max(
                            best,
                            0.13 * (1.0 - hypot(bx - eye[0], by - eye[1], bz - eye[2]) / 48.0),
                        )
            self._play_cooldown_cue("seabird", sim.time, 4.5, best)

        light = daylight(sim.time)
        wolf_gain = 0.0
        for animal in sim.animals.values():
            if animal.species != Species.WOLF or animal.sheltered:
                continue
            if light > 0.62 and animal.action not in (Action.HUNT, Action.CALL):
                continue
            wx, wz = sim.habitat.position(animal.cell)
            wy = sim.habitat.land[animal.cell].elevation + 0.6
            wolf_gain = max(
                wolf_gain, 1.0 - hypot(wx - eye[0], wy - eye[1], wz - eye[2]) / 48.0
            )
        self._play_cooldown_cue("wolf", sim.time, 14.0, 0.22 * wolf_gain)
        frost = max(0.0, -sin(tau * sim.time / SEASON_LENGTH) - 0.58) / 0.42
        if light >= 0.55 and sim.weather.rain < 0.25 and frost < 0.25:
            alt_song = max(0.0, 1.0 - max(0.0, eye[1]) / 34.0)
            self._play_cooldown_cue("songbird", sim.time, 9.5, 0.15 * alt_song)
        if lightning_intensity(sim.time, sim.weather.rain) > 0.45:
            self._play_cooldown_cue("thunder", sim.time, 12.0, 0.28)
