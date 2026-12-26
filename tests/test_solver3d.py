import json
import struct

import pytest
import torch

from sim3d.body import BodySolver, body_scene
from sim3d.run import DEFAULT, capture, simulate
from sim3d.scenes import make_scene
from sim3d.solver import Solver, WaterOptimizer


@pytest.fixture(scope='module', autouse=True)
def limit_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_learning_and_reload(tmp_path):
    net = WaterOptimizer(16)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    solver = Solver(make_scene('slosh', 512), net)
    before = net.head[-1].weight.clone()
    for _ in range(2):
        optimizer.zero_grad()
        loss, energy = solver.step(3, train=True)
        assert torch.isfinite(energy) and energy > 0
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        optimizer.step()
    assert not torch.equal(net.head[-1].weight, before)
    for filename in ('model.pt', 'model.bin'):
        path = tmp_path / filename
        if path.suffix == '.pt':
            net.save(path)
        else:
            net.export(path)
        loaded = WaterOptimizer.load(path, 'cpu')
        for a, b in zip(net.parameters(), loaded.parameters()):
            assert torch.equal(a, b)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match='Invalid'):
        WaterOptimizer.load(path, 'cpu')


def test_learned_step_improves_energy():
    scene = make_scene('dam', 1000)
    model = WaterOptimizer.load(DEFAULT, 'cpu')
    results = []
    for candidate in (model, None, WaterOptimizer(model.width)):
        solver = Solver(scene, candidate)
        target = solver.x + solver.v + solver.gravity
        solver.step(5)
        c, _, _ = solver.physics.evaluate(solver.x, target)
        results.append(solver.physics.energy(solver.x, target, c).mean().item())
    assert results[0] < min(results[1:])


def test_floating_body_and_replay(tmp_path):
    scene = body_scene('float', 512, 'cpu')
    net = WaterOptimizer.load(DEFAULT, 'cpu')
    path = tmp_path / 'example.nefo'
    simulate(scene, net, 5, 32, output=path)
    raw = path.read_bytes()
    n = struct.unpack('<I', raw[:4])[0]
    meta = json.loads(raw[4:4+n])
    assert n % 4 == 0 and meta['frames'] == 33
    assert len(raw) == 4 + n + 33 * 512 * 3 * 4
    heights = [s[1] for s in meta['sphereTrack']]
    assert min(heights) < heights[0] - .5
    assert max(heights[heights.index(min(heights)):]) > min(heights) + .1
    assert min(heights) >= scene.sphere[3] + 1.25


def test_plunge_contact():
    solver = BodySolver(body_scene('plunge', 512, 'cpu'), None)
    for _ in range(10):
        solver.step(3)
        sphere = solver.x.new_tensor(solver.sphere)
        distances = (solver.x - sphere[:3]).norm(dim=-1)
        assert distances.min() >= sphere[3] + .5 - 1.e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs require an NVIDIA device')
def test_graph_matches_eager():
    model = WaterOptimizer.load(DEFAULT, 'cuda')
    scene = make_scene('obstacle', 1024, device='cuda')
    a, b = Solver(scene, model), Solver(scene, model)
    graph = capture(a, 5)
    assert torch.equal(a.x, scene.x) and torch.equal(a.v, scene.v)
    for _ in range(3):
        graph.replay()
        b.step(5)
        torch.testing.assert_close(a.x, b.x, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(a.v, b.v, atol=2e-5, rtol=2e-5)
