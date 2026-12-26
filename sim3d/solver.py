"""A 3D preconditioned variant of nefo-fluid's learned iterative optimizer."""

import json
import time
from math import ceil, prod
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sim.optimizer import CoarseLevel

from .physics import GRAVITY, Physics


class Cells:
    """A fixed regular graph of 3D cells with dynamic particle membership."""

    def __init__(self, size, scale):
        self.shape = tuple(max(3, ceil(s / scale)) for s in size)
        self.scale = scale
        self.graph = self

    def bind(self, x):
        i, j, k = (x / self.scale).long().unbind(1)
        self.cluster = (i * self.shape[1] + j) * self.shape[2] + k
        count = x.new_zeros(prod(self.shape))
        count.index_add_(0, self.cluster, torch.ones_like(x[:, 0]))
        self.norm = count.clamp_min_(1.).view(-1, 1)

    def pool(self, values):
        summed = values.new_zeros((len(self.norm), values.shape[1]))
        return summed.index_add_(0, self.cluster, values) / self.norm

    def mean(self, values):
        # 27 neighbouring cells with reduced support at domain edges.
        volume = values.T.reshape(1, -1, *self.shape)
        pooled = nn.functional.avg_pool3d(volume, 3, stride=1, padding=1, count_include_pad=False)
        return pooled.flatten(2).squeeze(0).T


class WaterOptimizer(nn.Module):
    """Learn scalar relaxation and momentum for each particle.

    Pairwise pressure messages supply the fine-scale direction. Using scalar
    coefficients avoids a privileged component of the update.
    """

    scales = (8, 24)

    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.encoder = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width))
        self.levels = nn.ModuleList(CoarseLevel(width, 1) for _ in self.scales)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, cells):
        z = self.encoder(features)
        for block, cell in zip(self.levels, cells):
            z = block(z, cell)
        return torch.sigmoid(self.head(z))

    def save(self, path, **metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(version=1, width=self.width, state=self.state_dict(), **metadata), tmp)
        # On Windows a short concurrent checkpoint read can block replacement.
        for attempt in range(6):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05 * (2**attempt))

    def export(self, path, **metadata):
        """Portable inference-only weights, in state_dict order. No pickled objects."""
        path = Path(path)
        if path.suffix != '.bin':
            raise ValueError('Export path must end with .bin')
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = self.state_dict()
        flat = np.concatenate([v.cpu().numpy().ravel() for v in tensors.values()])
        flat.astype('<f4').tofile(path)
        spec = dict(version=1, width=self.width, dtype='float32-le',
                    shapes={k: list(v.shape) for k, v in tensors.items()}, **metadata)
        path.with_suffix('.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path, device):
        path = Path(path)
        if path.suffix == '.bin':
            spec = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            model = cls(spec['width'])
            tensors = model.state_dict()
            shapes = {k: list(v.shape) for k, v in tensors.items()}
            data = torch.from_numpy(np.fromfile(path, dtype='<f4'))
            if (spec['version'] != 1 or spec['dtype'] != 'float32-le' or
                    list(spec['shapes'].items()) != list(shapes.items()) or
                    len(data) != sum(v.numel() for v in tensors.values())):
                raise ValueError('Invalid 3D weights or tensor layout')
            offset = 0
            for tensor in tensors.values():
                tensor.copy_(data[offset:offset+tensor.numel()].view_as(tensor))
                offset += tensor.numel()
            return model.to(device).eval()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint['version'] != 1:
            raise ValueError('Unsupported 3D checkpoint')
        model = cls(checkpoint['width']).to(device)
        model.load_state_dict(checkpoint['state'])
        return model.eval()


class Solver:
    def __init__(self, scene, model=None):
        self.x, self.v = scene.x.clone(), scene.v.clone()
        self.physics = Physics(scene)
        self.model = model
        self.cells = [Cells(scene.size, scale) for scale in model.scales] if model else []
        self.gravity = self.x.new_tensor([0., -GRAVITY, 0.])

    def step(self, iterations=5, train=False):
        """Advance one frame. Without a model perform damped Jacobi on the
        same implicit potential. Training stops gradients between iterations.
        """
        if iterations < 1:
            raise ValueError('iterations must be positive')
        p = self.physics
        target = self.x + self.v + self.gravity
        x = p.project(target)
        previous = torch.zeros_like(x)
        for level in self.cells:
            level.bind(x)
        if train and self.model is None:
            raise ValueError('Training requires a WaterOptimizer')
        current = None
        loss = self.x.new_zeros(()) if train else None
        for k in range(iterations):
            # In training the previous proposal's loss already evaluated this state.
            if not train or k == 0:
                current = p.evaluate(x, target)
            if self.model is None:
                _, grad, diag = current
                delta = -0.32 * grad / diag[:, None]
            else:
                step, features = p.signals(current, x, target, previous, self.v, k)
                with torch.set_grad_enabled(train):
                    weights = self.model(features, self.cells)
                    if not train:
                        x, previous = p.move(x, step, previous, weights)
                        continue
                    delta = (.08 + .60 * weights[:, :1]) * step + .76 * weights[:, 1:] * previous
            with torch.set_grad_enabled(train):
                length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
                delta = delta / (2.0 * length).clamp_min(1.)
            raw = x + delta.detach()
            proposal = p.project(raw)
            previous = proposal - x
            x = proposal
            if train:
                current = p.evaluate(x, target)
                # Analytical dE/dx supplies the loss gradient. Stop clipped
                # components at hard contacts instead of learning wall reactions.
                g = current[1].masked_fill(x != raw, 0.)
                loss = loss + (delta * g).sum() / len(x)
        self.v.copy_(x - self.x)
        self.x.copy_(x)
        if train:
            return loss / iterations, p.energy(x, target, current[0]).mean()
