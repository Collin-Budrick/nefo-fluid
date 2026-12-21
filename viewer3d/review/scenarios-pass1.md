# Coordinator visual pass over all scenarios on 8800 (2026-12-14)
Setup: round-2 shader, c3-2lvl @ 30000, K=5, 5,000 particles, real time, surface view, plus a particles view where noted.

## Renderer (viewer3d/main.js): shader builder owns these
1. **Frame rate collapses to 2-10 fps.** The HUD shows "surface field: GPU, 13-33 ms/frame CPU to encode" in the
   scenarios (U-tube 25 ms, weir 33 ms, wave tank 30 ms, fountain 21 ms), and 4 ms on the plain dam break. The
   22-pass GPU field costs too much on the CPU. It must stay at 60 fps with under 2 ms of CPU encode per frame.
   Cache bind groups and pipelines, and don't rebuild passes per frame. Clip-related work is probably what scales
   with obstacles.
2. **The free surface reads as crushed ice / glass shards everywhere.**
   - Jagged crystalline spikes along the whole surface: plain dam break, hourglass, honey, fountain, wave tank.
   - Spray reads as clumps of clear ice cubes, not round droplets or streaks.
   - Too much refraction and highlight on small, sharp-edged fragments.
   - Smooth small fragments into round droplets, and keep the surface a continuous sheet.
3. **Obstacles hide the water.**
   - Solids, the pipe body, the weir, the U-tube divider and the beach render as opaque full-depth grey slabs.
   - Water behind or upstream of them is invisible: the weir's upstream reservoir, the pipe's high reservoir,
     the U-tube's left arm.
   - The GPU field skips `clipField`, so water is no longer clipped by obstacles.
   - Fix: add the GPU-side solid-distance clip; draw obstacles as glass or acrylic, or at least lighter and
     semi-transparent, so the water inside them is visible.
4. **The pipe renders as an open trough with water on top.** The water should run inside a clear tube.
5. **Most of the oil disappears in surface view.**
   - Only dense pure-oil clumps show yellow; mixed oil blends into the water colour.
   - The particles view shows oil everywhere.
   - Colour the field by a material fraction channel, so oil reads as an amber tint wherever its fraction
     is high.
6. **Camera framing is per scenario and often crops the tank.** U-tube, oil, hourglass and pipe crop the tank
   top, sides or bulbs. Frame each scenario's whole tank and its features.
7. **HUD problems.**
   - The tank tooltip ("fleet/c3-2lvl ... spray ... settled 0.10") overlaps the info panel.
   - "settled 0.10" and the dashed rest line are wrong for scenarios (pipe, U-tube, weir have their own rest
     levels). Compute them per scenario, or hide them.
8. **The wave-tank paddle is invisible.** The fountain nozzle and its jet are not visible either.

## Sim and scenarios (sim/scenarios.py + server): scenario agent owns these
1. **The sim is gas-like in every scenario.**
   - Spray is 17-59%. Pipe: mean height 1.28 m, then 4.9 m and 5.3 m at 15 s; particles leave through the tank
     top and fill the volume above.
   - c3-2lvl at K=5 was never trained on obstacles or multiple materials, so these scenarios are far out of
     distribution.
   - Fix:
     - re-test with K=10-15 and the classical Jacobi finish;
     - show the exact solver as the reference;
     - make the scenario default the setting that behaves;
     - ensure particles can never leave the tank (top lid or clamp).
2. **Oil and water never separate.** At 16 s they are fully mixed (IMMISCIBILITY = 0.0). Oil must rise and form
   a layer within a few seconds: check buoyancy (density in the energy), and add interface tension or
   immiscibility.
3. **Honey behaves like water.** It spreads as fast and as frothy as the water chamber; it should slump
   visibly slower.
4. **Fountain.** No visible rising jet. The water piles asymmetrically, low on the left and high on the right of
   the pedestal.
5. **Wave tank.** No coherent waves, only a choppy frothy layer; the paddle isn't visible.
6. **Hourglass.** The upper bulb is empty within 5 s (neck too wide?), and the funnel walls render as floating
   grey slabs.
7. **Sluice and weir.** The jet and the overflow are sprays of fragments, not a coherent jet or sheet.
8. **U-tube.** Levels are still unequal at 5 s (left 0.45, right 0.6); verify that they settle equal.
9. **Speed.** The sim step is 4-13 ms (110-338% of budget) at 5K particles in scenarios.
