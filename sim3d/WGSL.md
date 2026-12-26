# WaterOptimizer on WebGPU

This export implements one forward pass of the learned optimizer. It reads 12
features per particle and produces two sigmoid coefficients for relaxation and
momentum. The host still supplies the physics, cell membership, feature
construction, update limit, contacts and iteration loop from `sim3d/solver.py`.

## Export and verify

Run from the repository root with the simulation Python environment activated.

```sh
python -m sim3d.wgsl --weights sim3d/weights/water3d.bin --output runs/wgsl
python -m pytest -q tests/test_wgsl3d.py
```

Use `--weights runs/water3d.pt` to export your own trained checkpoint. The tests
use wgpu-py for GPU parity (tested with 0.33.0). Without wgpu-py only the host
layout tests run. The exporter itself needs no GPU.

Load all three files from the output directory.

- `water3d.bin` contains little-endian float32 weights in PyTorch state order.
- `water3d.json` is the manifest. It includes tensor shapes, offsets in float32
  elements, channel width, cell scales, bindings and ordered dispatches.
- `water.wgsl` includes the generated constants for these weights. Compile this
  generated file. The source in `sim3d/` needs the exporter to supply its constants.

## Buffer layout

Use a common explicit pipeline layout for all entry points. Bind group 0 is
visible to compute. Here N is the particle count, W is the model width, C is the
cell count on one level, and M is the largest C. All arrays are tightly packed.

| Binding | WebGPU buffer type | Data |
| --- | --- | --- |
| 0 | read-only-storage | Entire weight binary |
| 1 | read-only-storage | f32[N, 12] in the column order of `signals()` |
| 2 | read-only-storage | u32[4 + C + 1 + N] for one grid, described below |
| 3 | storage | f32[N, W] scratch for particle features |
| 4 | storage | f32[2 × M × W] scratch for pooled and normalized cell features |
| 5 | storage | f32[N, 2] output |

For each level, use `Cells.bind()` and `pack_cells()` or build the same data
in the host engine. Pack four header words `[nx, ny, nz, level]`, then C+1
prefix offsets, then N particle IDs grouped by cell. The level index starts at
zero. Each dimension is `max(3, ceil(tank_extent / scale))` in particle spacings.
For a projected position, floor each coordinate divided by the scale to obtain
`i, j, k`. Its cell index is `(i * ny + j) * nz + k`. Offsets start at 0, end at
N and count particle IDs. Empty cells have equal consecutive offsets. Every
particle must appear exactly once on each level to keep the scatter race-free.

## Execution

Build one bind group per level, changing only binding 2. Iterate through
`manifest.dispatch` in order. Each entry point uses W lanes per workgroup.

```js
for (const op of manifest.dispatch) {
  const level = op.level ?? 0;
  pass.setBindGroup(0, groups[level]);
  pass.setPipeline(pipelines[op.entry]);
  pass.dispatchWorkgroups(op.level === undefined ? particleCount : cellCounts[level]);
}
```

Dispatch exactly N workgroups for `encode` and `decode`, exactly C for `pool` and
`graph`. This version requires both counts within `maxComputeWorkgroupsPerDimension`
and W between 2 and 256. The graph pass averages the clipped 3×3×3 neighborhood,
including in-domain empty cells. GELU uses a normal CDF approximation.

Rebuild the cell lists at the projected start of each frame. Reuse them across
optimizer iterations and supply fresh features at each iteration. Given the
output pair `a, b`, the solver forms
`delta = (0.08 + 0.60 * a) * step + 0.76 * b * previous` before limiting and
projecting the move. The Python `infer()` helper allocates and reads back buffers
for verification. Reuse pipelines and buffers in an interactive engine.
