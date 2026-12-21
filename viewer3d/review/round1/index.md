# Water rendering review, round 1 (independent captures)

Captured 2026-12-14 04:26-04:42 UTC by an independent reviewer. No code was edited.

## Setup

- Own server: `NEFO_VIEWER_PORT=8799 ~/.venvs/nefo/bin/python -u server.py`, with its own state file
  (`state-8799.json`, since deleted). The owner's `state.json` was not touched.
- 1 tank, dambreak, 5,000 particles, PTX engine, K=10, real time, view "liquid surface (ray-marched field)",
  foam/colour "speed + compression", depth layers auto.
- Checkpoint: `runs/fleet/c3-2lvl/weights_015000.pt` (catalog label "fleet/c3-2lvl @ 15000").
  The catalog has no "c3-2lvl @ 15000 final": that run's final is "@ 30000 final". I used the 15000 snapshot.
- Browser: built-in browser pane, WebGPU, emulated viewport 1400x900.
  - The first 10 shots (`headon-*`, `oblique35-*`) are 1400x900 at DPR 1.
  - From the grazing set on, the pane changed DPR to 1.5, so those shots are 2100x1350.
  - GPU ms is not comparable between the two groups.
- Captures are the WebGL/WebGPU canvas itself, read back inside a requestAnimationFrame. They have no HUD and
  no HTML overlays: the tank label, the panels and the spray legend are not in the images. The HUD values below
  were read at the same instant.
- Camera poses were set exactly through the page's saved camera (localStorage), then a reload.
- State timing:
  - The dam break states were caught by wall clock after pressing Reset.
  - Slosh and 30 s were caught on HUD sim time.
  - The HUD updates only every 200 ms, so the sim time it shows trails the frame by up to 0.2 s.
  - At 0.3 s, for example, the HUD read 0.12-0.28 s.
- Columns:
  - "sim" is the HUD sim time.
  - "step" is the tank label's ms per step and its % of the 4 ms budget.
  - "field" is the surface-field worker ms.

## Disturbances during the run (read before judging)

- **Other agents were using the same browser pane.**
  - Tabs on :8798, :8811 and a docs file were opened and brought to the front over my tab, which pushed mine into
    the background. That throttled requestAnimationFrame, so I missed one window and fronted my tab again.
  - The tool reported "user clicked in this page" several times. The camera on my tab was moved twice by someone
    else, and two side-view shots came out head-on. I deleted those and re-shot them.
  - `closeup-settled30s.png` is at a camera someone else moved, still a close-up, and it shows the blue poke
    ring because a pointer was over the tank. I kept it because it shows the terracing well.
- **The checkpoint on my server was switched to `fleet/c3-60hz-b35 @ 30000 final`** by someone else between
  04:38:42 and 04:40:12. Switching back in the same server process failed with
  `engine failed (KeyError('levels.2.back.weight')): PyTorch slow path`, at 2.5 s per step.
  - That looks like a hot-swap bug in `server.py`/engine: going c3-60hz-b35 -> c3-2lvl does not rebuild the engine.
  - I restarted my server at about 04:41 and redid the splash shots on c3-2lvl @ 15000 with the engine.
- **The code changed under me.**
  - `main.js` was rewritten at 04:32:15 UTC; a new "Items" panel appeared. Shots up to `closeup-*` and the
    `rapid-*` set (before 04:31) ran the older `main.js`. Side, paused and splash shots ran the 04:32 `main.js`.
  - `server.py` on disk changed at 04:26 UTC. My first server (until 04:41) ran the pre-04:26 copy, and the
    restarted one runs the 04:26 copy.

## Shots

| file | angle | state | wall (UTC) | sim (HUD) | fps | GPU ms | field ms | step | seen live / in frame |
|---|---|---|---|---|---|---|---|---|---|
| headon-dambreak0.3s.png | head-on | dam break 0.3 s | 04:26:36.047 | 0.28 | 60 | 0.87 | 6.7 | 2.60 (65%) | Column reads as a flat blue cut-out with a gradient. Duplicate ghost tick labels ("0 0.6 m") appear only inside the water: refraction offset of the back labels. |
| headon-dambreak0.6s.png | head-on | dam break 0.6 s | 04:26:36.348 | 0.48 | 60 | 0.89 | 6.9 | 2.63 (66%) | The toe of the surge renders as grey cotton-wool lumps, not water. |
| headon-dambreak1.0s.png | head-on | dam break 1.0 s | 04:26:36.747 | 0.88 | 60 | 0.84 | 7.0 | 2.87 (72%) | The run-up sheet on the right wall is shown only as orange spray dots, with no liquid. There is a gap between the water and the left wall. |
| headon-slosh4s.png | head-on | slosh ~3.6 s | 04:26:39.753 | 3.57 | 60 | 0.87 | 7.2 | 3.19 (80%) | Jagged coastline-like free surface with islands. Spray dots fly above the tank top. |
| headon-settled30s.png | head-on | 30 s (wall; sim 27.3) | 04:27:05.754 | 27.33 | 60 | 1.30 | 7.1 | 3.55 (89%) | Water is still a ramp piled against the right wall (mean height 0.21 vs rest 0.10, spray 17%). The right edge is a straight vertical cut. |
| oblique35-dambreak0.3s.png | 35 deg above, 20 deg azimuth | dam break 0.3 s | 04:27:29.269 | 0.12 | 60 | 0.89 | 6.8 | 2.63 (66%) | Top surface faceted, like crumpled foil. |
| oblique35-dambreak0.6s.png | oblique | dam break 0.6 s | 04:27:29.590 | 0.52 | 60 | 0.80 | 6.3 | 2.98 (74%) | Top of the slab has white speckle noise. The toe is grey cotton blobs. |
| oblique35-dambreak1.0s.png | oblique | dam break 1.0 s | 04:27:29.978 | 0.88 | 60 | 0.92 | 6.8 | 3.10 (77%) | Dark vertical stripes and holes in the surface near the right wall. |
| oblique35-slosh4s.png | oblique | slosh 4.2 s | 04:27:33.523 | 4.17 | 60 | 1.10 | 6.5 | 4.27 (107%) | The surface top looks like grey rock or crystal shards with dark caves. |
| oblique35-settled30s.png | oblique | 30 s | 04:28:01.234 | 30.00 | 60 | 1.53 | 8.7 | 4.68 (117%) | Same as slosh: extruded jagged shards, nothing like a calm surface. |
| grazing-dambreak0.6s.png | low, eye ~0.16 m, 25 deg azimuth | dam break 0.6 s | 04:28:25.671 | 0.42 | 60 | 2.11 | 6.8 | 4.06 (101%) | Ghost duplicate labels inside the water. |
| grazing-dambreak1.0s.png | grazing | dam break 1.0 s | 04:28:26.065 | 0.78 | 60 | 1.83 | 6.9 | 4.21 (105%) | No top surface is visible at all: a flat cut-out. The dashed rest line kinks where it crosses the water edge. |
| grazing-slosh4s.png | grazing | slosh 4.1 s | 04:28:29.498 | 4.08 | 60 | 2.05 | 7.1 | 4.21 (105%) | Cut-out silhouette with bubble-wrap blobs along the edge. |
| grazing-settled30s.png | grazing | 30 s | 04:28:57.752 | 30.08 | 60 | 2.95 | 6.3 | 5.71 (143%) | **A square hole in the water body** (around x 1130-1150, y 540-560 px). Hard vertical steps in the silhouette at x ~835, ~1130 and ~1298 px look like field tile seams. |
| closeup-dambreak1.0s.png | close-up of the surface and front glass at the right half | dam break 1.0 s | 04:29:37.828 | 0.75 | 60 | 3.65 | 6.8 | 4.85 (121%) | The best-looking frame of the set: glossy rippled surface with highlights. Spray balls look like orange plastic beads. |
| closeup-slosh4s.png | close-up | slosh 4.0 s | 04:29:41.256 | 4.05 | 60 | 5.19 | 6.5 | 5.61 (140%) | Cookie-cutter extrusion: the front face is perfectly flat and walls are vertical. Grid lines behind pass through the water undistorted, so there is no visible refraction of the background. The rest line draws through the water. |
| rapid-closeup-slosh5s-00..29.png | close-up | slosh 5.0-6.3 s | 04:29:45.419 (burst start) | 5.02 -> 6.33 | 59-60 | 5.10-5.91 | 7.0 | 6.4-6.6 (160-165%) | 30 frames, every 3rd rendered frame, about 50 ms apart (15, 65, 116 ... 1466 ms); no capture gaps. **The silhouette reshuffles completely every 50 ms**: blobs pop in and out and bulges appear and vanish between consecutive frames. Mean abs diff is 7-10 levels and 6-9% of pixels change by more than 40 levels on every pair, with no single outlier frame: the boiling is constant, not occasional. |
| closeup-settled30s.png | close-up (camera moved by someone else; poke ring visible) | 30 s | 04:30:09.380 | 30.12 | 58 | 4.78 | 7.3 | 6.18 (155%) | The free surface is a **staircase of terraces** with vertical risers and flat treads, like extruded plastic. There is a floating hollow blob. |
| side-dambreak0.6s.png | end-on, from +x looking along the length so the slab depth shows | dam break 0.6 s | 04:30:48.537 | 0.52 | 60 | 1.62 | 7.5 | 5.44 (136%) | The slab reads as a thin flat sheet. |
| side-dambreak1.0s.png | end-on | dam break 1.0 s | 04:30:48.939 | 0.88 | 60 | 1.64 | 7.6 | 5.33 (133%) | **Water stacked as two boxes with a hard horizontal seam.** The lower part is a dark solid box. There is a cracked-glass hollow sphere. The right-wall sheet is all orange dots. |
| side-slosh4s.png | end-on | slosh 4.1 s | 04:33:52.021 | 4.10 | **30** | 1.45 | 8.5 | 6.57 (164%) | **Horizontal slicing and terracing through the slab depth**, like stacked plates, with a bust-shaped blob on top. The fps of 30 coincides with two capture loops encoding at once, so part of the drop may be mine. |
| side-settled30s.png | end-on | 30 s (sim paused at target) | 04:38:19.437 | 30.10 paused | 60 | 1.64 | 7.2 | 5.52 (138%) | Same terracing. A tall flat-faced box against the right wall. |
| side-settled30s-particles.png | end-on | same paused frame, particles view | 04:38:24.589 | 30.10 paused | 45 | 3.20 | - | - | Liquid (blue) particles fill the whole slab depth and a much taller column than the surface shows. |
| headon-settled30s-paused-surface.png | head-on | 30 s, paused | 04:38:41.180 | 30.10 paused | 30 | 2.52 | 8.5 | 5.52 (138%) | Comparison frame (surface). |
| headon-settled30s-paused-particles.png | head-on | same paused frame, particles view | 04:38:42.469 | 30.10 paused | 24 | 7.23 | - | - | **The surface view drops a large part of the liquid.** Blue particles (non-spray) reach about 0.55 m at the right wall and about 0.3 m mid-tank, but the surface is drawn lower and narrower. Blue clusters at x 600-950 px, 0.2-0.35 m are not rendered at all. Spray dots in the surface view are also drawn much smaller than in the particles view. |
| headon-splash-0000ms.png | head-on | poke splash at sim ~31.6 s, click at about x 787, y 609 css px | 04:42:41.699 | 31.58 | 60 | 2.96 | 9.4 | 10.59 (265%) | Frame of the click. |
| headon-splash-0150ms.png | head-on | splash +150 ms | 04:42:41.801 | 31.72 | 60 | 2.44 | 12.2 | 10.33 (258%) | |
| headon-splash-0400ms.png | head-on | splash +400 ms | 04:42:41.873 | 31.88 | 60 | 2.03 | 10.6 | 10.06 (252%) | **No crater, crown or plume is visible.** The splash mostly turns into more orange dots (spray 15.6% -> 19.7%). |
| headon-splash-0800ms.png | head-on | splash +800 ms | 04:42:41.962 | 32.20 | 59 | 1.90 | 9.7 | 10.47 (262%) | |
| headon-splash-1500ms.png | head-on | splash +1500 ms | 04:42:42.031 | 32.73 | 59 | 1.65 | 8.9 | 11.29 (282%) | Sim advanced only 1.15 s in 1.5 s of wall time ("real time" is not real time). |

The wall time on splash rows is when each frame was written; the frames themselves were grabbed at the listed
offsets after the click.

## Performance notes seen live

- **Render fps** was 60 with the camera at rest. It dropped to 24-45 fps right after switching views, and to
  30 fps in the end-on view, which may partly be my capture.
- **GPU time** was 0.8-1.5 ms at DPR 1 and 1.5-6 ms at DPR 1.5. The close-up is the most expensive at
  3.7-5.9 ms.
- **The surface-field worker took 6.3-15.6 ms per frame**, more than the GPU render.
- **Sim step time climbed steadily over the session**, from 2.6 ms (65% of budget) to 11.4 ms (285%). Sim time
  then fell behind wall time: 30 s of wall clock gave 27.3 s of sim early on and about 0.75x late.
