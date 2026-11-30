# Biome Simulation

**Orbit a procedurally generated archipelago.** Biome Simulation builds seeded island terrain with warped Perlin noise, then renders mountains, beaches, rivers, and vegetation in a Pygame window. Regenerate the world to explore a different seed or switch to the underwater view to see what grows below the surface.

![Pygame render of seeded islands with ridges, beaches, water, and trees](docs/assets/archipelago.png)

## Run locally

Use Python 3.12 or later.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

| Control | Action |
| --- | --- |
| Left drag or arrow keys | Orbit the terrain |
| Mouse wheel | Zoom |
| `R` | Generate terrain from a new seed |
| `V` / `G` | Toggle vegetation / wireframe |
| `U` | Switch between surface and underwater views |
| `P` | Cycle render scale |
| `Esc` | Quit |

### Look below the surface

![Underwater view of the same generated terrain with shallow seabed vegetation](docs/assets/underwater.png)

Both views come from the project’s software renderer. The terrain is a heightfield and the renderer projects and draws it from an orbit camera.

## Development

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests cover deterministic noise generation. See the [project goals](GOALS.md) for the episode-by-episode roadmap. Planning and narration drafts are kept locally in the ignored `plans/` and `content/` directories.

[MIT license](LICENSE)
