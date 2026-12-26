"""3D implicit-Euler potential and its analytic gradient on a Warp spatial hash.

All quantities are nondimensional. Particle mass, timestep and rest spacing
are one. The kernel normalizer cancels in rho / rho0. A hash-grid query visits
each neighbour directly, without a pair tensor, fixed capacity or skin.
"""

import math
from itertools import product

import torch
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()
wp.set_module_options({"enable_backward": False})

RADIUS = 2.6
H = wp.constant(RADIUS)
GRAVITY = 0.109  # 2.5 cm spacing, 60 Hz
STIFFNESS = 32.0


def _lattice():
    weights = {}
    for xyz in product(range(-2, 3), repeat=3):
        q = math.hypot(*xyz) / RADIUS
        weights[xyz] = max(0., 1 - q)**4 * (1 + 4*q)
    total = sum(weights.values())
    fills = [sum(w for p, w in weights.items() if p[0] >= i) / total for i in (1, 2)]
    return 1 / total, fills[0], math.log2(fills[0] / fills[1])


# Fit a compact wall cap through the two layers missing neighbours on a
# cubic rest lattice. Use the same function in the energy and derivative.
_inv, _a, _power = _lattice()
INV_REST = wp.constant(_inv)
A = wp.constant(_a)
POWER = wp.constant(_power)


@wp.func
def _obstacle(p: wp.vec3, sphere: wp.vec4, center: wp.vec3, half: wp.vec3):
    d = float(1.0e6)
    n = wp.vec3()
    if sphere[3] > 0.0:
        v = p - wp.vec3(sphere[0], sphere[1], sphere[2])
        d = wp.length(v) - sphere[3]
        n = wp.normalize(v) if wp.length(v) > 0.0 else wp.vec3(0., 1., 0.)
    if half[0] > 0.0:
        v = p - center
        q = wp.vec3(wp.abs(v[0]), wp.abs(v[1]), wp.abs(v[2])) - half
        outside = wp.max(q, wp.vec3())
        axis = int(wp.argmax(q))
        db = wp.length(outside) + wp.min(q[axis], 0.)
        if db < d:
            d = db
            n = wp.normalize(outside)
            if q[axis] <= 0.0:
                n[axis] = 1.0
            for k in range(3):
                if v[k] < 0.0:
                    n[k] = -n[k]
    return d, n


@wp.func
def _constrain(position: wp.vec3, size: wp.vec3, sphere: wp.vec4, center: wp.vec3, half: wp.vec3):
    r = wp.vec3(0.5, 0.5, 0.5)
    p = wp.min(wp.max(position, r), size - r)
    d, n = _obstacle(p, sphere, center, half)
    return wp.min(wp.max(p + wp.max(0.5 - d, 0.) * n, r), size - r)


@wp.kernel
def _project(x: wp.array(dtype=wp.vec3), size: wp.vec3, sphere: wp.vec4,
             center: wp.vec3, half: wp.vec3, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = _constrain(x[i], size, sphere, center, half)


@wp.kernel
def _move(x: wp.array(dtype=wp.vec3), step: wp.array(dtype=wp.vec3), last: wp.array(dtype=wp.vec3),
          weights: wp.array2d(dtype=float), size: wp.vec3, sphere: wp.vec4, center: wp.vec3,
          half: wp.vec3, out: wp.array(dtype=wp.vec3), change: wp.array(dtype=wp.vec3)):
    # Fused inference implementation of the differentiable training step in Solver.step.
    i = wp.tid()
    delta = (0.08 + 0.60 * weights[i, 0]) * step[i] + 0.76 * weights[i, 1] * last[i]
    raw = x[i] + delta / wp.max(1.0, 2.0 * wp.length(delta))
    proposal = _constrain(raw, size, sphere, center, half)
    out[i] = proposal
    change[i] = proposal - x[i]


@wp.func
def _cap(d: float):
    t = wp.max(0.0, 0.5 * (2.5 - d))
    b = A * wp.pow(t, POWER - 1.0)
    return 1.0 - b * t, 0.5 * POWER * b


@wp.kernel
def _density(grid: wp.uint64, x: wp.array(dtype=wp.vec3), size: wp.vec3,
             sphere: wp.vec4, center: wp.vec3, half: wp.vec3,
             compression: wp.array(dtype=float), boundary: wp.array(dtype=wp.vec3)):
    i = wp.hash_grid_point_id(grid, wp.tid())
    p = x[i]
    # Combine missing fractions multiplicatively to avoid double counting corners.
    fraction = float(1.0)
    df = wp.vec3()
    for k in range(3):
        d = wp.min(p[k], size[k] - p[k])
        if d < 2.5:
            f, g = _cap(d)
            df = f * df
            df[k] = fraction * g * (1.0 if p[k] < size[k]*0.5 else -1.0)
            fraction *= f
    dist, normal = _obstacle(p, sphere, center, half)
    if dist < 2.5:
        f, g = _cap(dist)
        df = f * df + fraction * g * normal
        fraction *= f
    rho = float(0.0)
    for j in wp.hash_grid_query(grid, p, H):
        r2 = wp.length_sq(p - x[j])
        if r2 < H*H:
            q = wp.sqrt(r2) / H
            u = 1.0 - q
            rho += u*u*u*u * (1.0 + 4.0*q)
    compression[i] = rho * INV_REST - fraction
    boundary[i] = -df


@wp.kernel
def _gradient(grid: wp.uint64, x: wp.array(dtype=wp.vec3), target: wp.array(dtype=wp.vec3),
              compression: wp.array(dtype=float), boundary: wp.array(dtype=wp.vec3), stiffness: float,
              grad: wp.array(dtype=wp.vec3), diag: wp.array(dtype=float)):
    i = wp.hash_grid_point_id(grid, wp.tid())
    p = x[i]
    c = wp.max(0.0, compression[i])
    own = boundary[i]
    force = wp.vec3()
    diagonal = float(0.0)
    for j in wp.hash_grid_query(grid, p, H):
        delta = p - x[j]
        r2 = wp.length_sq(delta)
        if r2 < H*H:
            u = 1.0 - wp.sqrt(r2) / H
            derivative = (-20.0 * INV_REST / (H*H) * u*u*u) * delta
            own += derivative
            force += wp.max(0.0, compression[j]) * derivative
            diagonal += wp.length_sq(derivative)
    grad[i] = p - target[i] + stiffness * (c * own + force)
    # Isotropic Gauss-Newton scale. Include near-active constraints for stability.
    diag[i] = 1.0 + stiffness * (diagonal + wp.length_sq(own))



@wp.kernel
def _signals(c: wp.array(dtype=float), grad: wp.array(dtype=wp.vec3), diag: wp.array(dtype=float),
             x: wp.array(dtype=wp.vec3), target: wp.array(dtype=wp.vec3), last: wp.array(dtype=wp.vec3),
             v: wp.array(dtype=wp.vec3), iteration: float,
             step: wp.array(dtype=wp.vec3), features: wp.array2d(dtype=float)):
    i = wp.tid()
    u = -grad[i] / diag[i]
    m = x[i] - target[i]
    step[i] = u
    features[i, 0] = 4.0 * wp.clamp(c[i], -0.3, 0.3)
    features[i, 1] = 10.0 * wp.max(c[i], 0.0)
    features[i, 2] = 0.1 * diag[i]
    features[i, 3] = 4.0 * wp.length(u)
    features[i, 4] = 4.0 * wp.length(m)
    features[i, 5] = 8.0 * wp.length(last[i])
    features[i, 6] = wp.length(v[i])
    features[i, 7] = 100.0 * wp.dot(u, last[i])
    features[i, 8] = 25.0 * wp.dot(u, m)
    features[i, 9] = 25.0 * wp.dot(m, last[i])
    features[i, 10] = 4.0 * wp.dot(u, v[i])
    features[i, 11] = 0.25 * iteration


class Physics:
    def __init__(self, scene, stiffness=STIFFNESS):
        self.stiffness = stiffness
        self.n = len(scene.x)
        self.device = wp.device_from_torch(scene.x.device)
        # Each axis has at least four buckets, even in a shallow tank.
        dims = [max(4, math.ceil(s / RADIUS)) for s in scene.size]
        self.grid = wp.HashGrid(*dims, device=self.device)
        self.grid.reserve(self.n)
        box = scene.box or (0.,)*6
        self.geometry = [wp.vec3(*scene.size), wp.vec4(*(scene.sphere or (0.,)*4)),
                         wp.vec3(*box[:3]), wp.vec3(*box[3:])]

    def _stream(self):
        # Also respect non-default PyTorch streams during CUDA graph capture.
        if not self.device.is_cuda:
            return wp.ScopedDevice(self.device)
        stream = torch.cuda.current_stream(self.device.ordinal)
        if getattr(self, '_stream_ptr', None) != stream.cuda_stream:
            self._stream_ptr = stream.cuda_stream
            self.warp_stream = wp.stream_from_torch(stream)
        return wp.ScopedStream(self.warp_stream, sync_enter=False)

    def project(self, x):
        out = torch.empty_like(x)
        with self._stream():
            wp.launch(_project, self.n, [_vec(x), *self.geometry, _vec(out)], device=self.device)
        return out

    def move(self, x, step, last, weights):
        out, change = torch.empty_like(x), torch.empty_like(x)
        with self._stream():
            wp.launch(_move, self.n, [_vec(x), _vec(step), _vec(last), wp.from_torch(weights.float()),
                                      *self.geometry, _vec(out), _vec(change)], device=self.device)
        return out, change

    def evaluate(self, x, target):
        c = x.new_empty(self.n)
        b = torch.empty_like(x)
        grad = torch.empty_like(x)
        diag = torch.empty_like(c)
        with self._stream():
            p, comp, boundary = _vec(x), wp.from_torch(c), _vec(b)
            self.grid.build(p, RADIUS)
            wp.launch(_density, self.n, [self.grid.id, p, *self.geometry, comp, boundary], device=self.device)
            wp.launch(_gradient, self.n, [self.grid.id, p, _vec(target), comp, boundary, self.stiffness,
                                         _vec(grad), wp.from_torch(diag)], device=self.device)
        return c, grad, diag

    def signals(self, current, x, target, previous, velocity, iteration):
        c, grad, diag = current
        step = torch.empty_like(x)
        features = x.new_empty(self.n, 12)
        with self._stream():
            wp.launch(_signals, self.n, [wp.from_torch(c), _vec(grad), wp.from_torch(diag),
                                         _vec(x), _vec(target), _vec(previous), _vec(velocity),
                                         float(iteration), _vec(step), wp.from_torch(features)], device=self.device)
        return step, features

    def energy(self, x, target, compression):
        return 0.5 * ((x - target).square().sum(-1) +
                      self.stiffness * compression.clamp_min(0.).square())


def _vec(t):
    return wp.from_torch(t, dtype=wp.vec3)
