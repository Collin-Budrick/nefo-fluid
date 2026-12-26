"""Repeatable synchronized throughput measurements with no viewer or recording."""

import argparse
import json
import statistics

import torch
import warp as wp

from .run import DEFAULT, simulate
from .scenes import make_scene
from .solver import WaterOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', nargs='+', type=int, default=[20_000, 50_000, 100_000])
    parser.add_argument('--frames', type=int, default=180)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--weights', default=DEFAULT)
    args = parser.parse_args()
    if min(args.frames, args.repeats, *args.counts) <= 0:
        parser.error('frames, repeats and particle counts must be positive')
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(4)
    model = WaterOptimizer.load(args.weights, 'cuda')
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          warp=wp.__version__, frames=args.frames, repeats=args.repeats)))
    for name in ('pool', 'dam'):
        for n in args.counts:
            scene = make_scene(name, n, device='cuda')
            for it in (3, 5):
                runs = [simulate(scene, model, it, args.frames) for _ in range(args.repeats)]
                metrics = {key: statistics.median(row[key] for row in runs)
                           for key in ('median_ms', 'mean_ms', 'final_rms_speed',
                                       'final_rms_compression', 'final_max_compression')}
                print(json.dumps(dict(scene=name, n=n, k=it, **metrics)), flush=True)


if __name__ == '__main__':
    main()
