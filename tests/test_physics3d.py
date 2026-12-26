"""Check the Warp force kernel independently of the learned optimizer."""

import pytest
import torch

from sim3d.physics import Physics, RADIUS
from sim3d.scenes import Scene


def _scene(x, sphere=None, box=None):
    return Scene(x, torch.zeros_like(x), (16., 16., 16.), sphere, box, "test")


def _cube(side):
    axis = torch.arange(side, dtype=torch.float32)
    return torch.cartesian_prod(axis, axis, axis)


def _dense_reference(x, target, stiffness):
    """All pairs in free space, including the density self term. No grid or wall model."""
    def weight(delta):
        q = delta.norm(dim=-1) / RADIUS
        return (1 - q).clamp_min(0).pow(4) * (1 + 4 * q)

    rest = weight(_cube(7).double() - 3).sum()

    def compression(p):
        return weight(p[:, None] - p[None, :]).sum(dim=1) / rest - 1

    p = x.double().requires_grad_()
    c = compression(p)
    energy = 0.5 * ((p - target.double()).square().sum() + stiffness * c.relu().square().sum())
    gradient, = torch.autograd.grad(energy, p)
    # The per-particle scale includes the Jacobians of inactive constraints.
    jac = torch.autograd.functional.jacobian(compression, p)
    diagonal = 1 + stiffness * jac.square().sum(dim=(0, 2))
    return c.detach().float(), gradient.float(), diagonal.float()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_evaluate_matches_dense_autograd(device):
    rng = torch.Generator().manual_seed(23)
    cloud = 5 + 0.78 * _cube(3) + 0.04 * torch.randn((27, 3), generator=rng)
    x = torch.cat((cloud, torch.tensor([[10., 11., 12.]])))  # isolated free particle
    target = x + 0.13 * torch.randn(x.shape, generator=rng)
    physics = Physics(_scene(x.to(device)), stiffness=17.)
    actual = physics.evaluate(x.to(device), target.to(device))
    expected = _dense_reference(x, target, physics.stiffness)
    assert expected[0].min() < 0 < expected[0].max()
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference, rtol=2e-5, atol=3e-5)


def test_wall_gradient_matches_finite_difference():
    # Translation leaves pair distances fixed, isolating the two overlapping wall caps.
    # All sites are strictly inside the box, so no hard projection is involved.
    x = _cube(3) * 0.75 + torch.tensor([0.75, 13.75, 6.])
    physics = Physics(_scene(x))
    _, gradient, _ = physics.evaluate(x, x)

    def energy(p):
        c, _, _ = physics.evaluate(p, x)
        return physics.energy(p, x, c).double().sum()

    for axis in (0, 1):
        step = torch.zeros(3)
        step[axis] = 1 / 128
        difference = (energy(x + step) - energy(x - step)) / (2 * step[axis])
        assert difference.abs() > 1
        torch.testing.assert_close(gradient[:, axis].double().sum(), difference, rtol=1e-3, atol=1e-3)


def test_rest_density_in_bulk_and_first_two_wall_layers():
    x = _cube(7) + torch.tensor([0.5, 4.5, 4.5])
    compression, _, _ = Physics(_scene(x)).evaluate(x, x)
    # Exclude the five free surfaces, where missing neighbours are intentional.
    line = compression.reshape(7, 7, 7)[:4, 3, 3]
    torch.testing.assert_close(line, torch.zeros_like(line), atol=2e-6, rtol=0)


def test_projection_clears_sphere_box_and_tank():
    scene = _scene(torch.tensor([
        [4., 4., 4.],       # sphere centre
        [3., 4., 4.],       # sphere interior
        [9.25, 8., 8.],     # inside the left box face
        [11.2, 8., 8.],     # outside but within a particle radius
        [7., 7., 7.],       # unconstrained
        [-1., 16., 0.],     # tank corner
    ]), sphere=(4., 4., 4., 2.), box=(10., 8., 8., 1., 1., 1.))
    physics = Physics(scene)
    projected = physics.project(scene.x)
    torch.testing.assert_close(projected, torch.tensor([
        [4., 6.5, 4.], [1.5, 4., 4.], [8.5, 8., 8.],
        [11.5, 8., 8.], [7., 7., 7.], [0.5, 15.5, 0.5],
    ]))
    torch.testing.assert_close(physics.project(projected), projected)
