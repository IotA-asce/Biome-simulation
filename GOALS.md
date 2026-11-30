# Project Goals

This repo builds a 3D biome simulation in iterative episodes (YouTube-friendly), starting from terrain generation and scaling up to vegetation, wildlife, and ecosystem dynamics.

Implementation stack: Python, pygame-ce and OpenGL (ModernGL).

## Core Goals

- Generate 3D terrain from Perlin noise (seeded, reproducible)
- Populate vegetation procedurally (noise + terrain constraints: elevation, slope, moisture)
- Simulate wildlife agents with traits (speed, vision, metabolism, temperament)
- Model basic needs and habits (hunger, thirst, rest, roaming, nesting)
- Implement food chains and predation (plants -> herbivores -> carnivores)
- Add herd / flock behavior (cohesion, separation, alignment) and threat response
- Make agents interact with terrain (navigation, slope limits, water avoidance/usage)
- Keep simulation performant (chunked rendering, spatial partitioning, fixed timestep)

## Episode Milestones (High Level)

1. Python/pygame scaffold + basic 3D renderer + reproducible seeded terrain
2. Terrain layers: waterline + temperature/moisture maps + biome classification
3. Vegetation pass 1: sprite/billboard placement via density maps + LOD by distance
4. Wildlife pass 1: agent loop (fixed timestep), needs, simple sensing + steering
5. Food chains: grazing + predation + energy budgets + stability controls
6. Herd behavior: cohesion/alignment/separation + threat response
7. Persistence: save/load seed + sim state + replay hooks
8. Tooling: debug overlays, time controls, population graphs

## First ecosystem iteration

Carrots, rabbits, and foxes now share a seeded habitat. The model covers plant growth and rot, individual traits and lifespans, hunting, freshwater, and reproduction. The HUD exposes populations and individual needs, and the camera can follow an animal while the user adjusts simulation speed. Burrows offer temporary refuge and expectant foxes can seek dens. Seeded weather affects plant growth and fox thirst. Rain-fed pools provide temporary drinking water and keep nearby soil moist. The pools support a frog lifecycle that depends on persistent water. A separate flower and bee lifecycle adds time-sensitive foraging and pollination. Coastal fish school, feed on algae, and spawn below the surface. Coastal birds connect the islands to the sea by diving for fish and bringing them back to shoreline nests.

## Definition of “Done” (v1)

- Given a seed, the same terrain/vegetation layout is reproduced
- At least 3 species exist (plant, herbivore, carnivore)
- Food chain is functional and populations remain bounded for extended runs
- Herding is visible and meaningfully affects survival
- App runs smoothly at real-time speeds on a typical laptop
