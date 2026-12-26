import pytest
import torch

from sim3d.scenes import SCENES, make_scene


def _check_lattice(scene, count):
    x, v = scene.x, scene.v
    size = x.new_tensor(scene.size)
    assert x.shape == v.shape == (count, 3)
    assert x.dtype == v.dtype == torch.float32
    assert x.is_contiguous() and v.is_contiguous()
    assert torch.isfinite(v).all()
    assert (x >= 0.5).all() and (x <= size - 0.5).all()
    assert (x % 1 == 0.5).all()
    # Distinct unit lattice sites imply a minimum separation of one spacing.
    i, j, k = x.long().unbind(dim=1)
    assert torch.unique((i * int(size[1]) + j) * int(size[2]) + k).numel() == count

    if scene.name == "obstacle":
        sphere = x.new_tensor(scene.sphere)
        box = x.new_tensor(scene.box)
        assert ((x - sphere[:3]).norm(dim=1) >= sphere[3] + 0.5).all()
        delta = (x - box[:3]).abs() - box[3:]
        assert (delta.clamp_min(0).norm(dim=1) >= 0.5).all()
    else:
        assert scene.sphere is None and scene.box is None


@pytest.mark.parametrize("count", (512, 1024, 4096, 10_000))
@pytest.mark.parametrize("name", SCENES)
def test_initial_state(name, count):
    scene = make_scene(name, count)
    assert scene.name == name
    _check_lattice(scene, count)
    x, v = scene.x, scene.v
    if name in ("pour", "drop"):
        moving = v[:, 1] < 0
        assert moving.any() and not moving.all()
        assert x[moving, 1].min() > x[~moving, 1].max() + 1
    elif name == "slosh":
        assert v[:, 0].mean() > 0 and v[:, 2].mean() < 0
    else:
        assert not v.any()
        if name in ("dam", "obstacle"):
            assert x[:, 0].max() < scene.size[0] / 2


def test_random_training_scenes():
    names = set()
    for seed in range(64):
        scene = make_scene("random", 513, seed)
        _check_lattice(scene, 513)
        again = make_scene("random", 513, seed)
        assert scene.name == again.name
        assert torch.equal(scene.x, again.x) and torch.equal(scene.v, again.v)
        assert scene.box == again.box and scene.sphere == again.sphere
        names.add(scene.name)
    assert names == set(SCENES)


@pytest.mark.parametrize("count", (64, 512, 1024, 4096, 10_000))
def test_obstacles_leave_projection_clearance(count):
    scene = make_scene("obstacle", count)
    size = torch.tensor(scene.size)
    sphere = torch.tensor(scene.sphere)
    box = torch.tensor(scene.box)
    # Clamping to the floor must not push a particle back into an obstacle.
    for center, extent in ((sphere[:3], sphere[3]), (box[:3], box[3:])):
        gap = torch.minimum(center, size - center) - extent
        assert (gap >= 1.25 - 1e-6).all()
    separation = ((sphere[:3] - box[:3]).abs() - box[3:]).clamp_min(0).norm() - sphere[3]
    assert separation >= 1.25


def test_invalid_request():
    with pytest.raises(ValueError):
        make_scene("missing", 512)
    with pytest.raises(ValueError):
        make_scene("pool", 0)
