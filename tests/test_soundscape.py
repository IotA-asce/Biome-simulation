from array import array

import pygame

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import LifeSimulation, Sex, Species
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
