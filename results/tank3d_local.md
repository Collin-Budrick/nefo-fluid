# Local 3D tank compute timings

The stock WebGPU tanks run on an NVIDIA GeForce RTX 4080 SUPER (driver 621.47),
Windows, Chromium 143 in headless mode, Node 24.13.0. The tank sources and shaders
are from `2725456`. Each row reports milliseconds per simulated 1/60 s frame.
The values are medians across three fresh browser runs of the corresponding
per-run statistic.

| Solver | Requested | Actual particles | GPU median (ms) | GPU p95 (ms) | Mean wall time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLIP | 20,000 | 19,712 | 0.72 | 0.79 | 0.87 |
| FLIP | 50,000 | 47,520 | 0.72 | 0.79 | 0.92 |
| APIC | 20,000 | 19,712 | 0.66 | 0.66 | 0.78 |
| APIC | 50,000 | 47,520 | 0.72 | 0.79 | 0.90 |
| PBF | 20,000 | 18,975 | 0.85 | 0.85 | 1.00 |
| PBF | 50,000 | 48,825 | 1.18 | 1.18 | 1.31 |

## Measurement

- Each tank starts from its seeded rest lattice with no bodies. For the first
  three frames a 0.12 m radius poke at (0.2, 0.2, 0.21) pushes along +x at 1 m/s.
- FLIP (99% FLIP blend) and APIC use two substeps with 40 red-black SOR sweeps per
  substep. PBF uses three substeps with four projection iterations per substep.
- After 30 warmup frames, WebGPU timestamp queries time 120 individual
  `Sim.encode` compute passes. Each pass includes solver work, diagnostics,
  heightfield, ripples and caustics. No renderer is initialized. Browser
  timestamps are quantized in approximately 0.066 ms increments.
- Wall time includes JavaScript encoding, submission and waiting for
  `queue.onSubmittedWorkDone()` once per ten frames. It measures throughput.
  Compile, initialization, query readback and final finite-state checks are excluded.
- PBF and grid-based tanks differ in initial water depth (0.28 vs 0.2543 m),
  resolution, volume handling and damping. This is a timing check on a lightly
  disturbed pool. It does not establish equal accuracy, long-term stability,
  splash quality or a speedup over a solver using a different workload.

## Reproduce

Run from the repo root in PowerShell with Node 22+ and a Chromium build with
NVIDIA WebGPU and timestamp queries. The script detects cached Playwright
Chromium on Windows. Set `BROWSER` to the full executable path to override it.

```powershell
1..3 | ForEach-Object { node sim3d/tank_baseline.mjs }
```

The runner opens an isolated headless profile and serves the two stock simulation
modules and WGSL shaders on loopback. It omits the PBF page's automatic
`main()` call in memory to avoid starting the UI. No external Node packages are required.
