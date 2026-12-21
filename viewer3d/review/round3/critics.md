# Round 3 verdicts: FAIL from all three critics

Basis: all 46 PNGs in `viewer3d/shots/round3/`, judged as images only (no server, no browser). The bar is
the owner's: "needs to look like water".

## The builder's claims, checked against the shots

| # | Claim | Verdict | Evidence |
|---|-------|---------|----------|
| 1 | 56–60 fps | **Met** | The HUD reads 56–60 fps, 1.1–2.8 ms GPU and 0.33–0.60 ms CPU encode in every `*-default.png`. |
| 2 | Smoother continuous surface | **Partly** | The outlines are smoother than round 2. But crests still form full-depth prisms (`fountain-closeup`, `hourglass-closeup`), and ice-cube chunks remain (`u_tube-oblique` at about 940,340 and 1200,360; `pipe-headon` at about 1000–1030, 640–670). |
| 2 | Round small bodies | **Partly** | The fountain blob is round-ish. The drops stuck to the glass are dark teardrops (`u_tube-oblique`, `u_tube-headon`). |
| 2 | Filled air pockets | **Not met** | Air pockets show as bored cylinders and portholes: `oil_mixed-grazing`, `oil_mixed-closeup`, `weir-headon`, `weir-oblique`, `fountain-closeup` (ring at about 440,795). |
| 2 | Spray as lenses | **Not met** | Spray shows as identical opaque white pearls: `hourglass-closeup`, `fountain-closeup`, `pipe-closeup`. |
| 3 | Obstacles clip the liquid; frosted or clear acrylic | **Mostly met** | The U-tube divider is frosted above the water and an empty void inside it (`u_tube-default`, `u_tube-closeup`). The liquid rounds off against solids (`weir-oblique`). |
| 4 | Pipe drawn as a glass tube | **Met, weakly** | It reads as a clear rectangular duct. The water in it is a short slug (`pipe-grazing`). |
| 5 | Oil and honey tinted amber | **Not met** | Honey is opaque orange-red with a muddy olive top (`honey_water-closeup`). Oil is a mustard-and-teal camouflage pattern (`oil_mixed-*`). |
| 6 | Whole-tank framing | **Not met** | Top and base are cropped in `hourglass-headon`, `oil_mixed-headon` and `u_tube-headon`. The top is cropped in `none-default`. The tank is too small in `wave_tank-default`. |
| 7 | Tooltip fixed | **Not met** | The tooltip still sits on the tank's top frame in every `*-default.png`, and over the tank in `wave_tank-default`. |
| 7 | Rest line computed around solids | **Inconsistent** | The tooltip's "settled" value never matches the dashed line (see C3). |
| 8 | Paddle visible | **Met** | `wave_tank-*` shows the paddle as an opaque slate block. |

Speed is fixed. The look is not. Across 46 shots, not one reads unambiguously as water. The nearest are
`none-headon` and `wave_tank-headon`, which pass only as flat-coloured diagrams of water.

---

## (A) Technical artist who ships water in games: **FAIL**

The body reads as a swimming-pool decal on a box. Everything above the waterline reads as plastic.

1. **The free surface is a 2D curve extruded through the depth, so it looks like corrugated roofing or a
   Toblerone.** Each crest becomes a straight prism running front to back, with identical highlights along
   its length. Nothing in the surface varies with z.
   - Shots: `fountain-closeup`, `fountain-oblique`, `hourglass-oblique`, `hourglass-closeup`, `weir-oblique`,
     `u_tube-oblique`, `honey_water-oblique`.
   - This is the single biggest "not water" cue.
2. **Seen from above, the top surface is grey film with salt-and-pepper glitter.** It has no water colour,
   just colourless cling film with per-pixel white or black speckle, plus rectangular bright blotches
   (terracing).
   - Shots: `none-closeup`, `none-oblique` (the blotches at about 470–620 and 720–800), `wave_tank-oblique`
     and `wave_tank-grazing` (black grit on the crest).
   - Water seen from above should be teal through Fresnel, not grey.
3. **The front face is flat cyan with a painted "giraffe" squiggle texture.** The texture is high contrast,
   the same scale at every distance, and plainly a texture.
   - Shots: `wave_tank-closeup`, `u_tube-grazing`, `none-grazing`, `fountain-grazing`.
   - There are no real caustics on the back panel or floor, and very little depth darkening.
4. **Every liquid silhouette has a screen-space sticker outline.** It is a bright inner line plus a grey
   outer halo, drawn around crests, drops and bubbles alike.
   - Shots: `hourglass-closeup`, `honey_water-closeup`, `none-default`, `weir-closeup`.
5. **Spray reads as styrofoam pellets or a snow globe.** The drops are all the same size, opaque white,
   grey-shaded and unstreaked. Round-1 item 9 was not done.
   - Shots: `hourglass-grazing`, `hourglass-closeup`, `fountain-closeup`, `pipe-closeup`.
6. **Air pockets are drilled tunnels.** Each void is extruded through the full depth, so you see cylinder
   walls and a porthole rim.
   - Shots: `oil_mixed-grazing`, `oil_mixed-closeup`, `weir-headon` (about 297,395 and 275,423),
     `weir-oblique`, `fountain-oblique` (about 520,590).
7. **Honey and oil are wrong materials.**
   - Honey is opaque orange-to-red paint with a muddy olive-brown top face (`honey_water-closeup`,
     `honey_water-default`).
   - The water chamber has olive-green blotches where honey bleeds into it (`honey_water-grazing`,
     `honey_water-headon`).
   - Oil is a camouflage or weather-radar mottle of mustard and teal, and the pure-oil clump is a flat
     opaque yellow cut-out like cheese (`oil_mixed-headon`, `oil_mixed-closeup`).
8. **There is no foam anywhere.** The wave crest at break (`wave_tank-oblique`) and the dam-break run-up
   (`none-default`) show no white aeration. Round-1 item 10 was not done.
9. **The environment is flat grey, so every highlight is grey.** That is a large part of why the surface
   reads as plastic or glass rather than wet. There is no softbox and no sky gradient.
10. **Dark opaque drops on the glass read as dirt or insects.** Shots: `u_tube-oblique` (about 190,30 and
    210,160), `u_tube-headon` (about 318,305 and 318,400), `pipe-headon` (about 280,345).

## (B) Physics-plausibility reviewer: **FAIL**

Renderer-caused problems are listed first. Sim-caused problems are marked **[sim]**; they are listed so
the renderer is not blamed for them, but the renderer must still draw them honestly.

1. **The drawn volume does not match the rest line.** With no net flow, every arm or chamber sits above
   its own rest line:
   - `honey_water-headon`: both chambers at about 0.18–0.20 m, line at about 0.13 m;
   - `u_tube-headon`: left arm at about 0.40 m, right at about 0.45 m, line at about 0.36 m (a sloshing
     U-tube cannot have both arms high);
   - `oil_mixed-headon`: the body fills to the line, plus a great deal of liquid above it.

   Either the line is wrong, or the iso or extrusion inflates the liquid. Measure the drawn area against
   particle count times area per particle.
2. **Liquid at solid and wall contacts is rounded or pulled away, as if it were a bar of soap.**
   - The weir's upstream body has a rounded nose that stops short of the crest (`weir-headon` at about
     x 635–670), and a rounded underside floating over the plinth (`weir-oblique`, `weir-grazing`).
   - Vertical crease seams run where the corner rounding starts (`weir-closeup` at about x 975,
     `u_tube-grazing` at about x 970).
   - Wetted contacts must be flush. Rounding belongs only to the free-surface rim.
3. **The U-tube divider is drawn wrong.**
   - Under the water it is a hollow notch, and its floor shows a rippled, glossy free surface
     (`u_tube-closeup`, `u_tube-oblique`). Water under a submerged wall has no free surface.
   - The left arm ramps down about 7 cm into the divider wall (`u_tube-headon`, x 470–570). A liquid can't
     hold that slope at a wall.
   - The water directly under the divider is lighter, as if thinner (`u_tube-grazing`), so the clip is
     affecting the depth extent or the absorption.
4. **Clear solids make the water look like it floats.**
   - The wave-tank beach is a thin plank with nothing under it. The water's underside follows the slope,
     so the body reads as a ship's hull (`wave_tank-grazing`, `wave_tank-headon`).
   - The hourglass funnel is almost invisible head-on, so the water is a V-wedge hanging in air
     (`hourglass-headon`).
   - `hourglass-oblique` shows the funnel as wide pale bands that look like light beams.
5. **Liquid in the pipe is an isolated slug.** The upper two-thirds of the pipe is empty except for
   floating beads (`pipe-oblique`, `pipe-grazing`). **[sim]** at 30% spray, but the renderer drops
   whatever thin film exists.
6. **Material separation is not drawn.** The honey bleeds into the water (an olive tint). Oil and water
   are a blend with no interface.
   - **[sim]** At 3.65 s the oil has not risen, and the largest pure-oil clump sits on the floor
     (`oil_mixed-headon`, lower left).
   - `oil_mixed-*` was captured at K=5 while every other scenario used K=15, so the shots are not
     comparable.
7. **[sim] Gas-like behaviour.**
   - 7–30% spray throughout. Hundreds of hovering beads (`hourglass-grazing`, `pipe-headon`).
   - The oil explodes to 1.0 m (`oil_mixed-headon`).
   - Honey ripples and sprays like water (`honey_water-closeup` shows beads above the honey).
8. **[sim] The scenarios show the wrong motion.**
   - Fountain: no jet column, only a single blob at 0.65 m. The level is 0.10 m left of the pedestal and
     0.27 m right of it (`fountain-headon`).
   - Hourglass: the neck flow is drops and dust, not a stream, and the upper surface is tilted about 10°
     (`hourglass-headon`).
   - Wave tank: one gumdrop mound 0.38 m tall, not a progressive wave (`wave_tank-headon`).
9. **The honey surface uses water shading.** It has the same small sharp crests, outline and grey
   highlights. Even with the sim fixed, honey needs a smoother, rounder rim and a thicker meniscus
   (`honey_water-oblique`).

## (C) UX and framing reviewer: **FAIL**

1. **The left info panel covers scenario content in most default views, not just the dam break.**
   - `pipe-default`: the upper reservoir is cut off at x 317.
   - `weir-default`: the inlet and the upstream body.
   - `hourglass-default`: the upper-left bulb.
   - `none-default`: the left quarter of the tank, including the water column.
   - It also cuts the tank's left edge in `fountain-default` and `honey_water-default`.
2. **The tooltip still sits on the tank.** It covers the top frame in `none`, `fountain`, `honey_water`,
   `hourglass`, `pipe`, `u_tube`, `oil_mixed` and `weir` `-default`, and floats inside the tank in
   `wave_tank-default` and `views-splats`.
3. **There are three rest-level numbers and none of them agree:**
   - the tooltip's "settled";
   - the dashed line;
   - an unlabelled black tick outside the left glass.

   | Shot | Tooltip "settled" | Dashed line | Left tick |
   |------|-------------------|-------------|-----------|
   | `none-headon` | 0.10 | about 0.17 m | about 0.13 m |
   | `honey_water-headon` | 0.08 | about 0.13 m | |
   | `u_tube-headon` | 0.17 | about 0.36 m | |
   | `pipe-headon` | 0.23 | about 0.38 m | |
   | `oil_mixed-headon` | 0.21 | about 0.41 m | |
   | `wave_tank-headon` | 0.12 | about 0.22 m | about 0.15 m |

   The legend lists "rest level" even where no line is drawn (`fountain-*`, `weir-*`).
4. **Framing is inconsistent and often crops.**
   - Head-on views crop the top and base in `hourglass-headon`, `oil_mixed-headon` and `u_tube-headon`.
   - The top frame is cut in `none-default`, and touches the image edge in `pipe-headon` and
     `fountain-headon`.
   - `wave_tank-default` is too far out: the tank fills about 45% of the width.
5. **Close-up and grazing presets miss their subject.**
   - `pipe-closeup` contains no water at all.
   - `weir-closeup` is mostly an empty frosted block, with no crest or overflow.
   - `oil_mixed-closeup` is a field of camouflage.
   - `oil_mixed-grazing` and `u_tube-grazing` sit below the waterline, so you never see the surface.
6. **The back panel has a smudge.** A blurred grey band runs across it at about 0.92 m, with a blurred
   vertical rod down the left side, in every head-on shot (`none-headon`, `weir-headon`, `fountain-headon`
   and others). It reads as dirt or a second frame, and it overlaps the 0.9 m label.
7. **Ruler labels are illegible behind the water.** Examples: `weir-headon` (".5"), `wave_tank-headon`
   (0.2–0.6 reduced to "m" stubs), `oil_mixed-headon` (0.4 garbled). The refraction is physical, but this
   is a measuring view: the labels need a legible copy on the glass frame outside the liquid.
8. **The legend doesn't match the view.**
   - The "liquid" swatch is royal blue, which matches `views-splats` but not the teal surface view.
   - The orange "spray" entry shows while "show spray metric" is off.

---

## Consolidated verdict: **FAIL**

Speed is fixed: 56–60 fps with under 0.6 ms of CPU encode. The obstacles, pipe and paddle are now visible.
It still does not look like water:

- the surface is an extruded plastic ribbon, grey from above, outlined like a sticker, glittering with
  noise;
- the body is a flat cyan with a painted pattern;
- spray is pearls, voids are tunnels, honey is orange paint and oil is camouflage.

## Ranked fix list for the builder (at most 10)

1. **Break the extrusion: make the surface vary along z and round off crests.**
   - Height becomes `h(x,z) = h2D(x) + A(x)·ripple(x, z, t)`:
     - two octaves of travelling ripple, wavelength 3–8 cm;
     - `A` up to 0.25 × the local crest height, scaled by the speed/foam channel, and 0 on still water.
   - Before extruding, curvature-limit the 2D SDF: blur or open it with a radius of about 1–1.5 cm where
     the curvature is high, so crests are rounded rather than knife-edged.
   - Pass when `fountain-closeup`, `hourglass-closeup` and `weir-oblique` show no straight front-to-back
     prisms.
2. **Shade the top surface as water seen from above.**
   - Mix reflection and refraction with Schlick Fresnel (F0 = 0.02).
   - The refracted ray goes into the body and picks up Beer–Lambert absorption with the round-1 item-4
     coefficients. A top view must come out teal, darker over deep water.
   - Delete the per-pixel speckle and the rectangular blotches.
   - Glints only where a real light gives N·H above about 0.995, filtered by footprint.
   - Add a softbox or sky-gradient environment so the highlights are long and white, not grey.
   - Shots to retest: `none-closeup`, `none-oblique`, `wave_tank-oblique`.
3. **Remove the screen-space silhouette outline.** Keep a single bright meniscus line only where the
   surface meets the front and back glass (|z| = HALF_DEPTH). Shots: `hourglass-closeup`,
   `honey_water-closeup`.
4. **Replace the painted squiggle on the front face.**
   - Let the back ruler show through with absorption only.
   - Move the caustics onto the back panel and floor: projected from the surface normals, 5–10% contrast,
     animated, wavelength tied to the ripple.
   - Use the round-1 depth colours: #6fb3c6 just under the surface, #2e6f8c at 0.5 m, #1d4f6a at the
     floor.
   - Shots: `wave_tank-closeup`, `u_tube-grazing`.
5. **Fill voids, and draw the rest as bubbles rather than tunnels.**
   - Close any enclosed 2D void under about 3 cm before extruding (morphological closing).
   - Draw larger voids as ellipsoids whose z-extent is at most 0.6 × the width, never the full depth, with
     a bright rim and no cylinder wall.
   - Shots: `oil_mixed-grazing`, `weir-oblique`, `fountain-oblique`.
6. **Make liquid meet solids and walls flush.**
   - Before taking the iso, extrapolate the liquid density into solid cells by one or two cells, then clip
     against the solid SDF. Apply corner rounding only to the free-surface rim.
   - Never draw a free surface where the liquid touches the underside of a solid.
   - The U-tube divider must look the same above and below the waterline.
   - Make the wave-tank beach a solid frosted wedge, and give the hourglass funnel visible frosted edges.
   - Shots: `weir-oblique`, `weir-closeup`, `u_tube-closeup`, `u_tube-headon`, `wave_tank-grazing`,
     `hourglass-headon`.
7. **Redo spray and foam (round-1 items 9–10).**
   - Spray: clear drops of 1.5–3 mm in a range of sizes, alpha 0.4–0.6, a specular dot plus a Fresnel rim,
     stretched along velocity by |v|/60 s (capped at 2–3 cm), with no grey diffuse shading.
   - Foam: white (#f4f8fb) wherever the speed+compression channel is high, at crests and run-up, decaying
     over 1–2 s.
   - Shots: `hourglass-grazing`, `fountain-closeup`, `wave_tank-oblique`.
8. **Fix the materials.**
   - **Honey:** translucent gold, with absorption of roughly (0.6, 2.5, 9) per metre for RGB, so it reads
     about #d89a2b thin and #8a4a12 deep. Give it a smooth, glossy top with no olive face.
   - **Oil:** blur the material fraction 2–3 cells and apply `smoothstep(0.35, 0.65)`, so the interfaces
     are clean and there is no camouflage. Tint pale amber (#e0b040) by transmission, not with opaque
     paint.
   - **Water:** zero the oil and honey tint where their fraction is under 0.15 (no olive bleed).
   - Shots: `honey_water-*`, `oil_mixed-*`.
9. **Fix the HUD and camera presets.**
   - Dock the tooltip inside the right panel.
   - Collapse the left info panel by default, or keep it outside the canvas fit area.
   - Fit every default and head-on preset to the tank's bounding box plus an 8% margin, inside the space
     between the panels.
   - Aim close-up and grazing at each scenario's feature at the waterline: the pipe inlet and outlet, the
     weir crest, the oil–water interface, the U-tube arm surfaces.
   - Re-shoot `oil_mixed` at K=15.
10. **Show one rest-level number.**
    - Print it on the dashed line (for example "rest 0.17 m"), and show the same value in the tooltip, or
      rename the tooltip value if it is a centroid.
    - Delete or label the left tick.
    - Hide the legend entry when no line is drawn.
    - Make the legend swatch teal, and show the spray dot only while the metric toggle is on.
    - Remove the blurred band and rod on the back panel at 0.92 m, or make it an obviously physical shadow
      that does not cover the 0.9 m label.

Out of scope for the renderer; pass to the scenario and sim owner:

- gas-like spray of 7–30%;
- oil not separating, and the pure-oil clump sinking;
- honey rippling and spraying;
- no fountain jet;
- the hourglass neck breaking into drops;
- the wave tank producing a single mound;
- the empty pipe.
