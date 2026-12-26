"""Compare one-step objective values on identical intermediate water states."""

import argparse
import hashlib
import math
from statistics import mean

import torch

from .run import DEFAULT
from .scenes import SCENES, make_scene
from .solver import Solver, WaterOptimizer


COUNTS = (1000, 2744)
FRAMES = (4, 10, 16, 28, 48)


@torch.no_grad()
def evaluate(device):
    trained = WaterOptimizer.load(DEFAULT, device)
    untrained = WaterOptimizer(trained.width).to(device).eval()
    cases = []
    for name in SCENES:
        for count in COUNTS:
            scene = make_scene(name, count, device=device)
            driver = Solver(scene)
            candidates = {
                "Jacobi": Solver(scene),
                "Zero": Solver(scene, untrained),
                "Learned": Solver(scene, trained),
            }
            for frame in range(1, max(FRAMES) + 1):
                driver.step(20)
                if frame not in FRAMES:
                    continue
                target = driver.x + driver.v + driver.gravity
                scores = {}
                for label, solver in candidates.items():
                    budgets = (3, 5, 80, 160) if label == "Jacobi" else (3, 5)
                    for k in budgets:
                        solver.x.copy_(driver.x)
                        solver.v.copy_(driver.v)
                        solver.step(k)
                        # Recompute compression at the final projected positions.
                        p = solver.physics
                        c, _, _ = p.evaluate(solver.x, target)
                        energy = p.energy(solver.x, target, c).double().mean().item()
                        if not math.isfinite(energy):
                            raise ValueError(f"Non-finite energy in {name}, N={count}, frame={frame}, {label} {k}")
                        scores[f"{label} {k}"] = energy
                cases.append((name, scores))
    return cases


def report(cases, device):
    all_scores = [scores for _, scores in cases]
    n = len(all_scores)
    digest = hashlib.sha256(DEFAULT.read_bytes()).hexdigest()
    print("# 3D water optimizer quality\n")
    print(f"Run `python -m sim3d.quality --device {device}` from the repository root.")
    print(f"The measured `sim3d/weights/water3d.bin` has SHA-256 `{digest}`.\n")
    print(f"Each of {n} cases starts from a shared position and velocity snapshot. "
          f"Each scene uses {COUNTS[0]:,} and {COUNTS[1]:,} particles. Snapshots come after "
          f"frames {', '.join(map(str, FRAMES))} of a separate trajectory using 20 damped "
          "Jacobi iterations per frame. No candidate advances the trajectory.\n")
    print("Lower energy means a better solution of the same one-step implicit Euler problem. "
          "The score per particle is half the squared distance from the gravity prediction "
          "plus half the stiffness times squared positive compression. Each snapshot has equal weight.\n")
    print("## Mean energy per particle, multiplied by 1,000\n")
    columns = [f"{method} {k}" for k in (3, 5) for method in ("Jacobi", "Zero", "Learned")]
    columns += ["Jacobi 80", "Jacobi 160"]
    print("| Scene | " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for scene in (*SCENES, "All"):
        rows = all_scores if scene == "All" else [s for name, s in cases if name == scene]
        values = [mean(s[key] for s in rows) for key in columns]
        print(f"| {scene} | " + " | ".join(f"{v * 1000:.5f}" for v in values) + " |")
    print("\nThe number in each heading counts iterations. Zero uses the untrained "
          "network with zero output logits. Its sigmoid gives fixed relaxation 0.38 "
          "and momentum 0.38. Jacobi uses damping 0.32 and no momentum.\n")
    print("## Paired comparisons\n")
    print("| Learned iterations | Baseline | Lower energy cases | Change in mean energy |")
    print("|---:|---|---:|---:|")
    for k in (3, 5):
        key = f"Learned {k}"
        for baseline in (f"Jacobi {k}", f"Zero {k}", "Jacobi 160"):
            wins = sum(s[key] < s[baseline] for s in all_scores)
            change = mean(s[key] for s in all_scores) / mean(s[baseline] for s in all_scores) - 1
            print(f"| {k} | {baseline} | {wins}/{n} | {change:+.2%} |")
    drift = [abs(s["Jacobi 80"] / s["Jacobi 160"] - 1) for s in all_scores]
    print(f"\nDoubling Jacobi from 80 to 160 iterations changes per-case energy by "
          f"{mean(drift):.3%} on average and {max(drift):.3%} at most, relative to the "
          "160-iteration value. This is a numerical reference with no guarantee of global optimality.\n")
    print("## Scope\n")
    print("The particle counts differ from the default training counts, but the scene families "
          "are familiar. Snapshots within each trajectory are correlated. Equal iteration counts "
          "can have different runtime costs. This test measures solver quality for a single step. "
          "It does not measure long-term stability, visual realism, or accuracy against measured water.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    report(evaluate(args.device), args.device)
