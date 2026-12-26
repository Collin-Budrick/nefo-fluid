"""Simulate water, benchmark full steps, and write portable 3D replays."""

import argparse
import base64
import json
from pathlib import Path
import statistics
import struct
import time

import torch
import warp as wp

from .body import BODY_SCENES, BodySolver, body_scene
from .scenes import make_scene, SCENES
from .solver import WaterOptimizer, Solver

DEFAULT = Path(__file__).with_name('weights') / 'water3d.bin'


@torch.no_grad()
def capture(solver, iterations):
    """Capture one whole step for the current geometry. Preserve initial state."""
    device = solver.x.device
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        x, v = solver.x.clone(), solver.v.clone()
        for _ in range(3):
            solver.step(iterations)
        with torch.cuda.graph(graph, stream=stream), wp.ScopedCapture(
                stream=solver.physics.warp_stream, external=True):
            solver.step(iterations)
        solver.x.copy_(x)
        solver.v.copy_(v)
    current.wait_stream(stream)
    return graph


def write_replay(path, scene, frames, label, track=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(name=scene.name, size=scene.size, sphere=scene.sphere, box=scene.box,
                solver=label, sphereTrack=track, fps=60, frames=len(frames), count=len(scene.x))
    header = json.dumps(meta).encode()
    header += b' ' * (-len(header) % 4)
    raw = struct.pack('<I', len(header)) + header + frames.numpy().astype('<f4', copy=False).tobytes()
    if path.suffix == '.html':
        template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
        encoded = json.dumps(base64.b64encode(raw).decode('ascii'))
        path.write_text(template.replace('/*INLINE*/null', encoded), encoding='utf-8')
    else:
        path.write_bytes(raw)


@torch.no_grad()
def simulate(scene, model, iterations, frames, graph=True, output=None):
    body = scene.name in BODY_SCENES
    solver = BodySolver(scene, model) if body else Solver(scene, model)
    track = [scene.sphere] if body and output else None
    gpu = scene.x.is_cuda
    captured = capture(solver, iterations) if gpu and graph and not body else None
    advance = captured.replay if captured else lambda: solver.step(iterations)
    positions = [solver.x.cpu().clone()] if output else None
    # Time unrendered blocks of up to ten steps. A replay includes transfer time.
    if gpu:
        torch.cuda.synchronize()
    timings = []
    for start in range(0, frames, 10):
        count = min(frames - start, 10)
        begin = time.perf_counter()
        for _ in range(count):
            advance()
            if output:
                positions.append(solver.x.cpu().clone())
                if body:
                    track.append(solver.sphere)
        if gpu:
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - begin) * 1e3 / count)
    c, _, _ = solver.physics.evaluate(solver.x, solver.x)
    if not torch.isfinite(solver.x).all() or not torch.isfinite(solver.v).all():
        raise FloatingPointError('nonfinite final state')
    label = 'NeFO 3D' if model else 'Jacobi'
    if output:
        write_replay(output, scene, torch.stack(positions), label, track)
    return dict(scene=scene.name, particles=len(scene.x), solver=label, iterations=iterations,
                frames=frames, captured=bool(captured), recorded=bool(output),
                median_ms=round(statistics.median(timings), 4),
                mean_ms=round(statistics.mean(timings), 4),
                final_rms_speed=round(solver.v.square().sum(1).mean().sqrt().item(), 6),
                final_rms_compression=round(c.clamp_min(0.).square().mean().sqrt().item(), 6),
                final_max_compression=round(c.max().clamp_min(0.).item(), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES + BODY_SCENES, default='obstacle')
    parser.add_argument('--count', type=int, default=4096)
    parser.add_argument('--frames', type=int, default=180)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--weights', default=DEFAULT)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--jacobi', action='store_true', help='Use fixed updates without the network')
    parser.add_argument('--eager', action='store_true', help='Disable CUDA graphs')
    parser.add_argument('--output', help='Record a .nefo file or self-contained .html viewer')
    args = parser.parse_args()
    if args.output and Path(args.output).suffix not in ('.html', '.nefo'):
        parser.error('output must end with .html or .nefo')
    if min(args.frames, args.iterations, args.count) < 1:
        parser.error('frames, iterations and count must be positive')
    torch.set_num_threads(4)
    model = None if args.jacobi else WaterOptimizer.load(args.weights, args.device)
    torch.set_float32_matmul_precision('high')
    factory = body_scene if args.scene in BODY_SCENES else make_scene
    scene = factory(args.scene, args.count, device=args.device)
    print(json.dumps(simulate(scene, model, args.iterations, args.frames, not args.eager, args.output)))


if __name__ == '__main__':
    main()
