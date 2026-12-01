from array import array

from types import SimpleNamespace

import pygame

from biome_sim.birds import Bird, Colony, Flight
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import Action, LifeSimulation, Sex, Species
from biome_sim.raptors import Hawk, IslandHawks, RaptorFlight
from biome_sim.soundscape import Soundscape, pcm


def test_footstep_samples_are_stereo_shaped_and_do_not_clip() -> None:
    samples = array("h")
    samples.frombytes(pcm("footstep", 22050, 2))
    assert len(samples) == 2 * round(0.16 * 22050)
    assert samples[::2] == samples[1::2]
    assert max(abs(value) for value in samples) < 16000
    assert samples[0] == samples[-1] == 0


def test_dummy_audio_reacts_to_weather_footfalls_and_mute(monkeypatch) -> None:
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = Soundscape()
    try:
        habitat = Habitat(
            2.2,
            0,
            {(0, 0): Ground(2, 0.1, 0.55), (1, 0): Ground(2, 0.1, 0.55)},
            frozenset(),
        )
        sim = LifeSimulation(habitat, 2026, populate=False)
        rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
        sim.weather.rain = 0.8
        audio.update(sim, (0, 0, 0), rabbit.id, following=True, paused=False, speed=1)
        assert (
            audio.channels["rain"].get_busy()
            and audio.channels["rain"].get_volume() > 0
        )
        rabbit.cell = (1, 0)
        audio.update(sim, (0, 0, 0), rabbit.id, following=True, paused=False, speed=1)
        assert audio.channels["footstep"].get_busy()
        audio.toggle()
        audio.update(sim, (0, 0, 0), rabbit.id, following=True, paused=False, speed=1)
        assert all(channel.get_volume() == 0 for channel in audio.channels.values())
    finally:
        pygame.mixer.quit()


def test_wildlife_cues_synthesize_cleanly_and_trigger(monkeypatch) -> None:
    for label, duration in (("hawk", 0.68), ("wolf", 1.25), ("seabird", 0.42)):
        samples = array("h")
        samples.frombytes(pcm(label, 22050, 2))
        assert len(samples) == 2 * round(duration * 22050)
        assert samples[::2] == samples[1::2]
        assert max(abs(value) for value in samples) < 23000

    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = Soundscape()
    try:
        habitat = Habitat(
            2.2,
            0,
            {(0, 0): Ground(2, 0.1, 0.55), (1, 0): Ground(2, 0.1, 0.55)},
            frozenset(),
        )
        sim = LifeSimulation(habitat, 2026, populate=False)
        wolf = sim._add_animal(Species.WOLF, Sex.FEMALE, (0, 0), adult=True)
        wolf.action = Action.HUNT
        sim.hawks = IslandHawks(None, habitat, 1, populate=False)
        sim.hawks.hawks.append(
            Hawk(
                id=1,
                position=(2.0, 5.0, 0.0),
                velocity=(0.0, -3.0, 0.0),
                hunger=0.5,
                flight=RaptorFlight.STOOP,
            )
        )
        sim.coastal = SimpleNamespace(
            colonies=[
                Colony(
                    nest=(0.0, 2.0, 0.0),
                    birds=[
                        Bird(
                            id=1,
                            female=True,
                            position=(1.5, 1.8, 0.0),
                            velocity=(0.0, -4.0, 0.0),
                            age=10.0,
                            lifespan=100.0,
                            hunger=0.4,
                            flight=Flight.DIVE,
                        )
                    ],
                )
            ]
        )
        audio.update(sim, (0, 1.0, 0), None, following=False, paused=False, speed=1)
        assert audio.channels["wolf"].get_busy()
        assert audio.channels["hawk"].get_busy()
        assert audio.channels["seabird"].get_busy()
    finally:
        pygame.mixer.quit()
