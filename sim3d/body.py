"""A moving obstacle and a vertically guided buoyant sphere for the water tank."""

import math

import torch
import warp as wp

from .physics import GRAVITY, A, POWER
from .scenes import make_scene
from .solver import Solver


BODY_SCENES = ('plunge', 'float')


def body_scene(name, count, device):
    if name not in BODY_SCENES or count < 512:
        raise ValueError('body scenes require plunge or float and at least 512 particles')
    scene = make_scene('pool', count, device=device)
    w, h, d = scene.size
    radius = .20*d
    scene.name = name
    scene.sphere = (w/2, float(scene.x[:, 1].max()) + radius + 1., d/2, radius)
    return scene


class BodySolver(Solver):
    """One staggered rigid step per fluid step, without rotation or friction.

    Fluid forces lag the solid by one step. Cap the explicit coupling speed to
    avoid crossing an entire particle in a frame at impact.
    """

    def __init__(self, scene, model):
        super().__init__(scene, model)
        self.scene = scene
        self.sphere = scene.sphere
        self.frame = 0
        self.speed = 0.
        self.mass = .50 * (4 * math.pi / 3) * self.sphere[3]**3

    def step(self, iterations=5, train=False):
        self.frame += 1
        x, y, z, r = self.sphere
        if self.scene.name == 'plunge':
            y = max(r + 1.25, self.scene.sphere[1] - r*(1. - math.cos(.9*self.frame/r)))
        else:
            self.speed = max(-.65, min(.65, self.speed - GRAVITY))
            y = max(r + 1.25, min(self.scene.size[1] - r - 1.25, y + self.speed))
            self.speed = y - self.sphere[1]
        self.sphere = (x, y, z, r)
        self.physics.geometry[1] = wp.vec4(*self.sphere)
        target = self.x + self.v + self.gravity
        result = super().step(iterations, train=train)
        if self.scene.name == 'float':
            self.speed += self._reaction(target) / self.mass
        return result

    def _reaction(self, target):
        # The solid receives the opposite pressure and hard-contact impulses.
        c, grad, _ = self.physics.evaluate(self.x, target)
        offset = self.x - self.x.new_tensor(self.sphere[:3])
        radius = offset.norm(dim=1)
        d = radius - self.sphere[3]
        normal = offset / radius[:, None].clamp_min(1.e-6)
        cap = (0.5 * (2.5 - d)).clamp_min(0.)
        derivative = 0.5 * float(POWER) * float(A) * cap.pow(float(POWER) - 1.)
        fraction = torch.ones_like(d)
        for axis, extent in enumerate(self.scene.size):
            dist = torch.minimum(self.x[:, axis], extent - self.x[:, axis])
            fraction *= 1. - float(A) * (0.5*(2.5 - dist)).clamp_min(0.).pow(float(POWER))
        pressure = self.physics.stiffness * c.clamp_min(0.) * fraction * derivative
        contact = (grad * normal).sum(1).clamp_min(0.) * (d < .5001)
        return float(-((pressure + contact) * normal[:, 1]).sum())
