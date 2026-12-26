import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sim3d.solver import Cells, WaterOptimizer
from sim3d.wgsl import export, infer, pack_cells


WEIGHTS = Path(__file__).resolve().parents[1] / 'sim3d' / 'weights' / 'water3d.bin'


def test_export_layout(tmp_path):
    export(WEIGHTS, tmp_path)
    assert (tmp_path / 'water3d.bin').read_bytes() == WEIGHTS.read_bytes()
    model = WaterOptimizer.load(tmp_path / 'water3d.bin', 'cpu')
    manifest = json.loads((tmp_path / 'water3d.json').read_text())
    offset = 0
    for name, value in model.state_dict().items():
        assert manifest['offsets_f32'][name] == offset
        offset += value.numel()
    assert (tmp_path / manifest['shader']).is_file()


def test_cell_ranges():
    cells = Cells((24, 24, 32), 8)
    cells.bind(torch.tensor([[23., 23., 31.], [0., 0., 0.], [0., 0., 8.], [0., 0., 1.]]))
    data = pack_cells(0, cells)
    assert data[:4].tolist() == [3, 3, 4, 0]
    assert data[4:-4].tolist() == [0, 2] + [3] * 34 + [4]
    assert data[-4:].tolist() == [1, 3, 2, 0]


@pytest.mark.parametrize('checkpoint', ['public', 'small'])
def test_webgpu_matches_pytorch(tmp_path, checkpoint):
    wgpu = pytest.importorskip('wgpu')
    if not wgpu.gpu.enumerate_adapters_sync():
        pytest.skip('No WebGPU adapter available')
    weights = WEIGHTS
    if checkpoint == 'small':
        # A fresh optimizer has zero output and back projections. Give every
        # layer nonzero parameters so both graph blocks affect the result.
        weights = tmp_path / 'test.pt'
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(117)
            model = WaterOptimizer(width=16)
            for block in model.levels:
                block.back.weight.uniform_(-.3, .3)
                block.blocks[0].norm1.bias.uniform_(-.2, .2)
            model.head[-1].weight.uniform_(-.4, .4)
            model.save(weights)

    model = WaterOptimizer.load(weights, 'cpu')
    export(weights, tmp_path)
    generator = torch.Generator().manual_seed(978)
    size = (81, 49, 29)
    positions = torch.rand((513, 3), generator=generator) * torch.tensor(size)
    positions[0] = 0
    positions[1] = torch.tensor(size) - .1
    positions[2:66] = positions[1]
    cells = [Cells(size, scale) for scale in model.scales]
    for grid in cells:
        grid.bind(positions)
    features = torch.randn((len(positions), 12), generator=generator)
    with torch.no_grad():
        expected = model(features, cells).numpy()
    assert np.ptp(expected, axis=0).min() > .001
    device = wgpu.gpu.request_adapter_sync(power_preference='high-performance').request_device_sync()
    try:
        actual = infer(tmp_path, device, features, cells)
    finally:
        device.destroy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
