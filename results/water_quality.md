# 3D water optimizer quality

Run `python -m sim3d.quality --device cuda` from the repository root.
The measured `sim3d/weights/water3d.bin` has SHA-256 `40e432451f6a591a8925681a1377cf2b6312c6e5321c87f4d395ad6fca200702`.

Each of 60 cases starts from a shared position and velocity snapshot. Each scene uses 1,000 and 2,744 particles. Snapshots come after frames 4, 10, 16, 28, 48 of a separate trajectory using 20 damped Jacobi iterations per frame. No candidate advances the trajectory.

Lower energy means a better solution of the same one-step implicit Euler problem. The score per particle is half the squared distance from the gravity prediction plus half the stiffness times squared positive compression. Each snapshot has equal weight.

## Mean energy per particle, multiplied by 1,000

| Scene | Jacobi 3 | Zero 3 | Learned 3 | Jacobi 5 | Zero 5 | Learned 5 | Jacobi 80 | Jacobi 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pool | 19.24109 | 16.30782 | 12.76079 | 16.36300 | 13.26235 | 11.75633 | 11.64489 | 11.64435 |
| dam | 38.02205 | 32.12566 | 27.25209 | 32.24955 | 27.10152 | 24.89164 | 23.95576 | 23.94454 |
| slosh | 21.39056 | 18.23173 | 14.67461 | 18.36408 | 15.19406 | 13.56062 | 13.37793 | 13.37697 |
| drop | 29.22722 | 25.55941 | 20.57114 | 24.52132 | 20.65609 | 18.96740 | 18.44395 | 18.43952 |
| pour | 30.58685 | 25.43322 | 21.10033 | 25.27690 | 20.95097 | 19.36557 | 18.75340 | 18.74601 |
| obstacle | 38.02543 | 33.01867 | 28.39684 | 32.75574 | 28.00554 | 25.86260 | 24.79528 | 24.78409 |
| All | 29.41553 | 25.11275 | 20.79263 | 24.92177 | 20.86176 | 19.06736 | 18.49520 | 18.48925 |

The number in each heading counts iterations. Zero uses the untrained network with zero output logits. Its sigmoid gives fixed relaxation 0.38 and momentum 0.38. Jacobi uses damping 0.32 and no momentum.

## Paired comparisons

| Learned iterations | Baseline | Lower energy cases | Change in mean energy |
|---:|---|---:|---:|
| 3 | Jacobi 3 | 60/60 | -29.31% |
| 3 | Zero 3 | 60/60 | -17.20% |
| 3 | Jacobi 160 | 0/60 | +12.46% |
| 5 | Jacobi 5 | 60/60 | -23.49% |
| 5 | Zero 5 | 60/60 | -8.60% |
| 5 | Jacobi 160 | 0/60 | +3.13% |

Doubling Jacobi from 80 to 160 iterations changes per-case energy by 0.021% on average and 0.145% at most, relative to the 160-iteration value. This is a numerical reference with no guarantee of global optimality.

## Scope

The particle counts differ from the default training counts, but the scene families are familiar. Snapshots within each trajectory are correlated. Equal iteration counts can have different runtime costs. This test measures solver quality for a single step. It does not measure long-term stability, visual realism, or accuracy against measured water.
