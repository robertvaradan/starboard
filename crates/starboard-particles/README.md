# starboard-particles

GPU particles on top of `starboard-render`.

- **`base`**: particle states in one GPU buffer, slot layouts and a slot allocator,
  compute programs (the game's WGSL recipes, composed through the render core's
  group 0 and hooks), instanced draws, and weighted blended smoke as a post step.
  A `RenderFeature`: add it to a view, queue instances, and the view's frame runs
  the programs and draws them.
  Draws may opt in to soft edges against the scene depth (`DrawRecipe::soft`).
- **`oneshot`** (feature): age-driven bursts. Every state is a pure function of the
  burst's age, so replay, seeking and slow motion need no saved GPU state.
- **`continuous`** (feature): emitters over time (looping and simulated).

Where there is no compute (WebGL2) particles simulate on the CPU and draw from
data textures; see [`docs/cpu-path.md`](docs/cpu-path.md).

Recipes, assets and tuning belong to the game; nothing of a game's data is in this
crate. See [`docs/spacesim-parity.md`](docs/spacesim-parity.md) for what the base
and one-shot layers reproduce exactly for the first game's explosions, and what a
recipe must do to keep state buffers bit-identical.
