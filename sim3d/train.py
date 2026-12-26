"""Train on the energy of the model's own 3D water trajectories."""

import argparse
import math
import random
import time

import torch

from .body import BODY_SCENES, body_scene, BodySolver
from .scenes import make_scene
from .solver import Solver, WaterOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--counts', nargs='+', type=int, default=[1024, 2048, 4096])
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--bodies', action='store_true', help='Include moving and buoyant spheres')
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--seed', type=int, default=317)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', default='runs/water3d.pt')
    parser.add_argument('--export', help='Also write a .bin + .json inference bundle at completion')
    parser.add_argument('--init', help='Fine-tune a saved model, resetting the optimizer')
    args = parser.parse_args()
    if args.export and not args.export.endswith('.bin'):
        parser.error('export must end with .bin')
    if min(args.counts + [args.steps, args.width, args.iterations]) < 1:
        parser.error('counts, steps, width and iterations must be positive')

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = (WaterOptimizer.load(args.init, args.device).train() if args.init
             else WaterOptimizer(args.width).to(args.device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters on {args.device}', flush=True)
    start = time.perf_counter()
    remaining = 0
    for i in range(args.steps):
        fraction = i / args.steps
        if remaining == 0:
            # Start fresh scenes frequently, then include impacts and settling.
            remaining = rng.randint(8, int(16 + 80*fraction))
            count = rng.choice(args.counts)
            if args.bodies and count >= 512 and rng.random() < .25:
                scene = body_scene(rng.choice(BODY_SCENES), count, args.device)
                solver = BodySolver(scene, model)
            else:
                scene = make_scene('random', count, rng.randrange(2**31), args.device)
                solver = Solver(scene, model)
        remaining -= 1
        for group in opt.param_groups:
            group['lr'] = args.lr * (.55 + .45 * math.cos(math.pi*fraction))
        opt.zero_grad(set_to_none=True)
        loss, energy = solver.step(args.iterations, train=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .05, error_if_nonfinite=True)
        opt.step()
        if (i+1) % 100 == 0 or i+1 == args.steps:
            elapsed = time.perf_counter() - start
            print(f'{i+1:5d} {scene.name:9s} {len(scene.x):5d} E/N {energy.item():.6g} '
                  f'grad {norm.item():.4g} elapsed {elapsed:.1f}s', flush=True)
            model.save(args.output, steps=i+1, seed=args.seed, iterations=args.iterations)
    if args.export:
        model.export(args.export, steps=args.steps, seed=args.seed, iterations=args.iterations, bodies=args.bodies)


if __name__ == '__main__':
    main()
