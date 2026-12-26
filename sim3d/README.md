# NeFO 3D water

This fork adds a trained particle-water solver alongside the original 2D project.
All three spatial coordinates participate in the density computation, pressure
forces and graph pooling. The model predicts two coefficients per particle for
each solver iteration. The physics kernels determine the force directions.

![A breaking wave against two obstacles in the replay viewer](../results/water3d.png)

## Try it

From the repository root on Windows with Python 3.12 and uv, run the following in PowerShell.
The commands use the tested NVIDIA build of PyTorch. For CPU only, replace
`cu128` with `cpu` and pass `--device cpu` to the simulation.

```powershell
uv venv --python 3.12
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r sim3d/requirements.txt
.venv\Scripts\python.exe -m sim3d.run --scene obstacle --count 8192 --frames 210 --output runs/obstacle.html
Start-Process .\runs\obstacle.html
```

The first run compiles the Warp kernels. The HTML file contains a recorded
trajectory and an offline WebGL2 viewer. Drag to orbit, scroll to zoom, use Space
to pause and the arrow keys to step. To store just the positions, change
the output extension to `.nefo` and open that file in [viewer.html](viewer.html).
Omit `--output` for timing runs. Binding the viewer to 60 fps sets playback speed.

All other examples assume an activated environment and a shell at the repo root.

| Scene | Initial condition |
| --- | --- |
| `pool` | A resting rectangular pool under gravity |
| `dam` | A tall column collapsing into an empty tank |
| `slosh` | A lateral impulse along both horizontal axes |
| `drop` | A roughly spherical drop above the pool |
| `pour` | A finite jet with downward and lateral velocity |
| `obstacle` | A dam break with a stationary sphere and box |
| `plunge` | A sphere driven vertically through the surface |
| `float` | A guided sphere at half the fluid density responding to pressure and contact |

The last two scenes use eager execution and require at least 512 particles.
The floating body moves only vertically. Its explicit coupling uses the
previous frame's reaction and limits impact speed. It is an experiment in
buoyancy, with no rotational dynamics or general rigid-body contacts.

## Train and verify

The included [weights](weights/water3d.bin) occupy 370,952 bytes in FP32.
The [manifest](weights/water3d.json) specifies the tensor order and shapes.
The model has 92,738 parameters. Training uses the model's own trajectories
with randomized pool, slosh, dam, drop, jet and obstacle scenes. The
`--bodies` flag includes the two moving-sphere scenes. No external dataset is needed.

```sh
python -m sim3d.train --steps 6000 --counts 1024 2048 4096 --seed 317 --iterations 5 --bodies --output runs/water3d.pt --export runs/water3d.bin
python -m sim3d.run --weights runs/water3d.bin --scene float --count 4096 --frames 180 --output runs/float.html
python -m sim3d.quality --device cuda
python -m sim3d.bench
uv pip install pytest wgpu==0.33.0
python -m pytest -q tests
```

The published run took about 107 seconds on one RTX 4080 SUPER. GPU reductions
can vary between runs. The training script saves a local checkpoint every 100
steps and at completion. Use `--init` to fine-tune with a fresh AdamW optimizer.
The quality script always evaluates the included weights. The benchmark accepts
`--weights`. Use `--jacobi` with `sim3d.run` to compare with fixed steps.

[WebGPU export](WGSL.md) covers the neural network from input features to
coefficients. The complete simulator runs with PyTorch and Warp on CPU or
CUDA. The exported shader requires a host that computes the forces and applies
the updates. The viewer uses WebGL2 for playback only.

## Measurements

Measured on Windows, RTX 4080 SUPER, Python 3.12, PyTorch 2.11.0+cu128 and Warp
1.20.1. Each row uses five iterations per step, with CUDA graphs and PyTorch
float32 matmul precision set to `high`. Times are the median of three runs of
180 frames, each measured in synchronized blocks of ten. Graph setup, recording
and rendering are excluded. See [all results including three iterations](../results/water3d_timings.jsonl).

| Particles | Pool ms/frame | Dam ms/frame | Dam final RMS compression |
| ---: | ---: | ---: | ---: |
| 20,000 | 2.48 | 2.68 | 3.54% |
| 50,000 | 3.71 | 3.97 | 5.17% |
| 100,000 | 7.46 | 7.79 | 6.16% |

The 4 ms target is tight at 50,000 particles and was missed at 100,000.
Three iterations are faster but raise the 50,000-particle dam's final RMS
compression to 10.60%. Compression here measures positive local density error.
It is not a direct measure of total volume loss. The 50,000-particle pool
still moved at 0.134 spacings/step RMS after 600 frames in a separate run.

The [stock WebGPU tanks](../results/tank3d_local.md) ran faster in their
own tests, at about 0.9 to 1.3 ms of wall time near 50,000 particles. They
use different domains, particle counts and disturbances. These measurements
do not establish equal visual or physical quality.

Across [60 shared initial states](../results/water_quality.md), five learned
iterations gave 23.49% lower mean one-step energy than five damped Jacobi
iterations, 8.60% lower than the untrained network, and 3.13% higher than the
160-iteration numerical reference. Each method gets an identical state for
each comparison. This measures optimization error for a single physics step.
It does not establish accuracy against real water.

## Implementation

- [physics.py](physics.py) uses a Warp hash grid and the 3D Wendland C2 shape
  with support of 2.6 particle spacings. The normalization cancels against
  cubic lattice rest density. A fitted cap accounts for missing neighbours at
  walls. Each step minimizes inertia plus a one-sided compression penalty,
  with hard geometric projection. There is no explicit viscosity or surface tension.
- [solver.py](solver.py) feeds twelve scalar features to a 64-channel network
  reusing the upstream [CoarseLevel](../sim/optimizer.py). It pools into
  cells of 8 and 24 spacings, exchanges information across 3×3×3 neighbourhoods,
  and predicts bounded relaxation and momentum. Every move is limited to half
  a spacing. A unit timestep corresponds to 1/60 s for a spacing of 2.5 cm.
- [train.py](train.py) uses the analytic energy gradient at each proposed
  iterate, stops history between iterations, and masks clipped contact
  components. This approximates the derivative at curved contacts.
- [body.py](body.py) feeds the sphere pose into the same 3D collision and
  pressure code. [run.py](run.py) captures fixed-geometry CUDA steps and
  writes the replay. The original 2D solvers and exported weights remain separate.

See the upstream [license](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.md).
