# Round 1 verdicts: FAIL from all three critics (optics, surface artifacts, art direction)

Only `closeup-dambreak1.0s` reads as water. Scores run 1-4 out of 10 across the head-on, oblique, grazing,
close-up, side, splash and rapid views.

## Not defects (keep them)
- The ghost "0" labels are refraction plus total internal reflection at the side glass, which is physical.
- The kink in the dashed line at the waterline when viewed grazing is correct refraction.
- Ruler lines that run straight through the flat slab head-on are correct.

## The fixes, in priority order (line numbers are for main.js as of 04:32 UTC)

1. **Continuous cross-section through the slab.** Causes: plates, seams, terraces, square holes, cliffs, a
   field that isn't Lipschitz, and overstepping.
   - Shots: `side-*`, `closeup-settled30s`, `grazing-settled30s`, `rapid-*`.
   - `thick` is a separable square maxFilter (lines 511-519), which makes axis-aligned plateaus.
   - extrude (697-698) switches between a fully round profile (`r = halfZ`) and a box (`r = EDGE_ROUND`),
     plus a hard `min(s.z*1.6, HALF_DEPTH)`.
   - Fix:
     - drop the max filter and use a smooth (Gaussian-blurred) inside-depth or medial thickness;
     - make the profile continuous with no select, e.g. z-half-extent = `HALF_DEPTH*smoothstep(0, 0.035, s.z)`
       or `min(H, sqrt(δ(2T-δ)))`;
     - smoothstep the corner radius.
2. **Liquid that never becomes surface.** Spray is removed from the density (985-994), so the run-up sheet and
   jets vanish into orange beads. iso 0.45 (344/406/437) is above the peak of a one-particle sheet (about 0.41).
   - Fix:
     - splat spray at weight 0.5-1, with hysteresis: enter below 2 neighbours, leave at 4 or more, hold
       about 100 ms, fade the weight over about 100 ms;
     - lower the iso to about 0.3, or normalise it;
     - consider anisotropic 2D kernels (Yu-Turk) so sheets stay connected.
3. **Temporal stability (outline reshuffles every 50 ms).**
   - Causes:
     - spray-flag toggling;
     - a hard iso on a density that sits near the iso;
     - a per-build grid EMA with keep = iso = 0.45 (a coin flip);
     - topology flips in the void flood-fill;
     - the field lagging the dots by a frame or more;
     - interpolation stalling at a = 1.
   - Fix:
     - Laplacian or EMA smoothing in particle space before splatting (0.5 toward the neighbour mean);
     - a time-based EMA, well clear of the iso;
     - hysteresis on spray and on void fill;
     - build the field on the GPU (see 8) so there is no lag.
4. **Absorption is about 40x real water; colour comes from a fake depth darkening.**
   - `LIGHT_SIGMA` (11, 3.6, 1.4) darkens by `panelDepth` and `floorDepth`. `SIGMA` (16, 4.5, 2.2)/m makes
     the end-on view navy.
   - Fix:
     - `SIGMA` about (3.5, 1.0, 0.5);
     - `LIGHT_SIGMA` about (0.5, 0.15, 0.06), or drop the depth factors;
     - glow only through (1 - transmit).
   - Art-direction targets: about #6fb3c6 just under the surface, #2e6f8c at 0.5 m, #1d4f6a at the floor.
5. **Normals and march from ONE smooth field.**
   - `normalAt` mixes the B-spline `fieldSmooth` with the bilinear `field(q)`.z (707-715), which shows up as
     facets on the cell grid.
   - Fix:
     - fieldSmooth returns the whole vec4;
     - 2 refinement steps (`t += sdfSmooth`) after the hit;
     - eps about 0.5 x cell size.
   - Delete the geometric wobble (701-704; slope about 0.7, which breaks the step bound) and keep foam as
     shading only.
   - Blur the foam channel.
   - Fade the froth noise by footprint and drop its frequency to about 70/m.
6. **Inside march.** 28 steps can't cross 1.6 m end-on, so the cap fallback invents a path, which makes the
   seam and the hollow cracked spheres.
   - Fix:
     - solve the z exit analytically and march only xy through the 2D field;
     - bisect the exit;
     - feather the TIR choice; no binary select.
7. **Meniscus.** The 4 mm convex EDGE_ROUND reads as mercury.
   - Fix:
     - r ≈ 0 for full-depth water;
     - lift the surface near each pane: `d2 -= 0.0025*exp(-(HALF_DEPTH-|z|)/0.0027)`;
     - drop the fake meniscus add;
     - a bright line at the waterline (#f5fbff) and a silver TIR band seen from below.
8. **Build the field on the GPU.** The CPU worker costs 6-15 ms at 5K and lags a frame or more.
   - Draw particles as additive point sprites into R16F at about 0.5 s per cell, then a separable Gaussian.
   - Get distance from a jump-flood, or trace the density with a gradient-bounded step.
   - Target: < 0.5 ms at 10K particles.
9. **Spray look.**
   - Beauty view: small clear droplets (about 1.5-2 mm), #eef5f9, opacity 0.5-0.6, a specular dot plus a
     Fresnel rim, stretched along velocity by |v|/60 s (capped at 2-3 cm), no shadow casting.
   - The orange #e4572e only behind a "Show spray metric" toggle, off by default.
10. **Foam must be white.**
    - albedo #f4f8fb lit at 0.9-1.1, never darkened by depth;
    - aeration raises scattering toward white and is never mixed to grey;
    - bubble specks inside the body;
    - decay over 1-2 s.
11. **Lighting and staging.**
    - Lights:
      - key: directional at (-1.2, 3, 2), #fff4e6, 2.2;
      - back/rim: (0, 2.2, -2.5), #dcecff, 1.4;
      - hemisphere: #eef4fa / #7f8990, 0.7.
    - Floor #a3abb1; background gradient #e9edf0 to #b9c1c7.
    - A softbox environment, for long highlights on the glass and the surface.
    - Front glass edges #9fd4c8 at opacity 0.08-0.10.
    - Caustics on the back panel and floor from the ripple Laplacian.
    - No particle shadows in surface view; ACES tone mapping, or AgX with exposure 1.1.
12. **Camera.**
    - Default elevation 18-22°, azimuth about 20°, target (0, 0.22, 0), FOV 30. The water fills about
      55-60% of the frame height.
    - The rest line goes on the front glass, crisp and unrefracted, with a mean-level tick.

## North star
A thin aquarium lit from above and slightly behind:
- clear teal water, glassy just under the surface and deepening to blue-green at the floor;
- the free surface is a smooth, slowly moving sheet, with a bright meniscus at the glass and a silver mirror
  band when seen from below;
- caustic ripples on the ruled back panel and the floor;
- in a dam break, the toe rolls over as white foam with fine bubbles, and thin bright motion-streaked
  droplets arc off the crests and fall back in;
- once settled, a flat surface on the rest line with only the caustic shimmer moving.

Note: the sim itself is still gas-like (17% spray, about 2x rest height at 30 s). That is being fixed in
training, not in the renderer. The renderer must still show the liquid that is there, with no missing
clusters.
