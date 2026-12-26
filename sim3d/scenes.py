"""Initial states for 3D water. Distances are in spacings, velocities in spacings per step."""

import math
import random
from dataclasses import dataclass

import torch


SCENES = ("pool", "dam", "slosh", "drop", "pour", "obstacle")


@dataclass
class Scene:
    x: torch.Tensor
    v: torch.Tensor
    size: tuple[float, float, float]
    sphere: tuple[float, float, float, float] | None
    box: tuple[float, float, float, float, float, float] | None
    name: str


def _block(count, width, depth):
    """Fill from the floor up. Only the last horizontal layer may be incomplete."""
    i = torch.arange(count, device="cpu")
    return torch.stack((i % width, i // (width * depth), i // width % depth), dim=1).float() + 0.5


def make_scene(name: str, count: int, seed: int = 0, device="cpu") -> Scene:
    """Build an exact-count Y-up tank. 'random' samples and varies a named training scene."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed) if name == "random" else None
    if rng:
        name = rng.choice(SCENES)
    if name not in SCENES:
        raise ValueError(f"unknown 3D scene {name!r}")

    # Generate on the CPU so the same seed selects the same lattice sites on all devices.
    depth = max(6 if name == "obstacle" else 4, math.ceil(count ** (1 / 3)))
    width = height = 2 * depth
    size = (float(width), float(height), float(depth))
    box = sphere = None
    speed = rng.uniform(0.7, 1.3) if rng else 1.0
    if name in ("dam", "obstacle"):
        span = rng.uniform(0.62, 0.85) if rng else 0.75
        x = _block(count, round(span * depth), depth)
        v = torch.zeros_like(x)
        if name == "obstacle":
            # Leave room for a projected particle between each obstacle and the walls.
            gap = 1.25
            radius = 0.20 * depth
            hx, hy, hz = 0.10 * depth, 0.24 * depth, 0.15 * depth
            sphere = (0.55 * width, max(0.29 * depth, radius + gap),
                      max(0.31 * depth, radius + gap), radius)
            box = (0.81 * width, hy + gap, min(0.69 * depth, depth - hz - gap), hx, hy, hz)
    elif name in ("drop", "pour"):
        moving = max(1, round(count * (rng.uniform(0.12, 0.20) if rng else 0.16)))
        pool = _block(count - moving, width, depth)
        if name == "drop":
            # Keep the nearest lattice sites to the cube centre to form a spherical drop.
            side = math.ceil((2 * moving) ** (1 / 3))
            blob = _block(side ** 3, side, side)
            distance2 = (blob - side / 2).square().sum(dim=1)
            blob = blob[distance2.topk(moving, largest=False).indices]
            left = (width - side) // 2
            velocity = (0.0, -0.30, 0.0)
        else:
            # A finite, downward-moving jet above the pool. No particles are spawned later.
            side = math.ceil(math.sqrt(moving / depth))
            blob = _block(moving, side, side)
            left = width // 4
            velocity = (0.32, -0.90, 0.10)
        back = (depth - side) // 2
        if rng:
            left = rng.randint(0, width - side)
            back = rng.randint(0, depth - side)
        blob[:, 0] += left
        blob[:, 1] += height - 1 - int(blob[:, 1].max())
        blob[:, 2] += back
        x = torch.cat((pool, blob))
        v = torch.zeros_like(x)
        v[-moving:] = v.new_tensor(velocity) * speed
    else:
        x = _block(count, width, depth)
        v = torch.zeros_like(x)
        if name == "slosh":
            v[:, 0] = 0.42 * speed
            v[:, 2] = -0.18 * speed

    if rng and rng.getrandbits(1):
        x[:, 0] = width - x[:, 0]
        v[:, 0].neg_()
        if sphere:
            sphere = (width - sphere[0], *sphere[1:])
        if box:
            box = (width - box[0], *box[1:])

    return Scene(x.to(device), v.to(device), size, sphere, box, name)
