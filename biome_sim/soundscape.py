"""Original procedural audio for the observer view."""

from __future__ import annotations

from array import array
from math import exp, hypot, sin, tau

import pygame

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell
from biome_sim.life import LifeSimulation, Species
from biome_sim.weather import daylight


def pcm(sound: str, rate: int, channels: int) -> bytes:
    durations = {
        "wind": 5.0,
        "rain": 4.0,
        "hive": 2.0,
        "footstep": 0.16,
        "frog": 0.61,
        "thump": 0.28,
    }
    seed = {
        "wind": 201,
        "rain": 415,
        "hive": 331,
        "footstep": 42,
        "frog": 752,
        "thump": 983,
    }[sound]
    rng = Mulberry32(seed)
    samples: list[float] = []
    slow = fast = 0.0
    fade = 0 if sound in ("footstep", "frog", "thump") else round(0.16 * rate)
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
        if not enabled:
            return
        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            rate, sample_format, channels = pygame.mixer.get_init()
            if sample_format != -16:
                return
            for label in ("wind", "rain", "hive", "footstep", "frog", "thump"):
                self.sounds[label] = pygame.mixer.Sound(
                    buffer=pcm(label, rate, channels)
                )
            if pygame.mixer.get_num_channels() < len(self.sounds):
                pygame.mixer.set_num_channels(len(self.sounds))
            for index, label in enumerate(self.sounds):
                channel = pygame.mixer.Channel(index)
                self.channels[label] = channel
                if label not in ("footstep", "frog", "thump"):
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
        self._frog_calls(sim, eye, speed)
        self._rabbit_alarm(sim, eye, speed)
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
