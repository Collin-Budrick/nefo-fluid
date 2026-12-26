"""Export WaterOptimizer for WebGPU. Run python -m sim3d.wgsl --help."""

import argparse
import json
from pathlib import Path

import numpy as np

from .solver import WaterOptimizer


def export(weights, output):
    model = WaterOptimizer.load(weights, 'cpu')
    if not 2 <= model.width <= 256:
        raise ValueError('The shader needs 2 to 256 channels per workgroup')
    output = Path(output)
    if Path(weights).resolve() == (output / 'water3d.bin').resolve():
        raise ValueError('Export to a separate directory to preserve the source metadata')
    offsets = {}
    size = 0
    for name, value in model.state_dict().items():
        offsets[name] = size
        size += value.numel()

    def offset(layer):
        return str(offsets[layer + '.weight']) + 'u'

    constants = [f'const WIDTH = {model.width}u;']
    for key, layer in [('ENC_IN', 'encoder.0'), ('ENC_OUT', 'encoder.2'),
                       ('HEAD_NORM', 'head.0'), ('HEAD_IN', 'head.1'), ('HEAD_OUT', 'head.3')]:
        constants.append(f'const {key} = {offset(layer)};')
    levels = []
    for i in range(len(model.scales)):
        layers = [offset(f'levels.{i}.blocks.0.{name}')
                  for name in ('norm1', 'projection', 'norm2', 'mlp.0', 'mlp.2')]
        layers.append(offset(f'levels.{i}.back'))
        levels.append('Level(' + ', '.join(layers) + ')')
    constants.append('const LEVELS = array(' + ', '.join(levels) + ');')
    dispatch = [dict(entry='encode')]
    for i in range(len(levels)):
        dispatch.extend([dict(entry='pool', level=i), dict(entry='graph', level=i)])
    dispatch.append(dict(entry='decode'))
    # Keep the ordinary portable checkpoint layout. Its JSON companion doubles
    # as the WebGPU manifest, with offsets in f32 elements rather than bytes.
    model.export(output / 'water3d.bin', weights='water3d.bin', shader='water.wgsl',
                 scales=model.scales, offsets_f32=offsets, dispatch=dispatch,
                 bindings=['weights', 'features', 'cells', 'nodes', 'coarse', 'output'])
    source = Path(__file__).with_name('water.wgsl').read_text(encoding='utf-8')
    (output / 'water.wgsl').write_text('\n'.join(constants) + '\n\n' + source, encoding='utf-8')


def pack_cells(level, cells):
    """Pack Cells.bind membership into stable cell ranges, including empty cells."""
    cluster = cells.cluster.cpu().numpy()
    count = np.prod(cells.shape)
    offsets = np.bincount(cluster, minlength=count).cumsum()
    members = np.argsort(cluster, kind='stable')
    return np.concatenate(([*cells.shape, level, 0], offsets, members)).astype('<u4')


def infer(directory, device, features, cells):
    """Reference dispatch using wgpu-py. Rebuilds buffers and pipelines for a single forward pass."""
    import wgpu

    directory = Path(directory)
    manifest = json.loads((directory / 'water3d.json').read_text(encoding='utf-8'))
    width = manifest['width']
    n = len(features)
    if features.shape != (n, 12) or not n:
        raise ValueError('Expected nonempty [N, 12] features')
    if [cell.scale for cell in cells] != manifest['scales'] or any(len(c.cluster) != n for c in cells):
        raise ValueError('Expected one bound cell grid per model scale')
    counts = [int(np.prod(c.shape)) for c in cells]
    if max(n, *counts) > device.limits['max-compute-workgroups-per-dimension']:
        raise ValueError('Particle or cell count exceeds one-dimensional dispatch limit')

    def upload(data):
        return device.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.STORAGE)

    weights = upload((directory / manifest['weights']).read_bytes())
    inputs = upload(features.detach().cpu().numpy().astype('<f4', copy=False).tobytes())
    nodes = device.create_buffer(size=4 * n * width, usage=wgpu.BufferUsage.STORAGE)
    coarse = device.create_buffer(size=8 * max(counts) * width, usage=wgpu.BufferUsage.STORAGE)
    result = device.create_buffer(size=8 * n, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    layout = device.create_bind_group_layout(entries=[
        dict(binding=i, visibility=wgpu.ShaderStage.COMPUTE,
             buffer=dict(type='read-only-storage' if i < 3 else 'storage')) for i in range(6)])
    groups = []
    for level, grid in enumerate(cells):
        buffers = [weights, inputs, upload(pack_cells(level, grid)), nodes, coarse, result]
        groups.append(device.create_bind_group(layout=layout, entries=[
            dict(binding=i, resource=dict(buffer=b, size=b.size)) for i, b in enumerate(buffers)]))
    module = device.create_shader_module(code=(directory / manifest['shader']).read_text(encoding='utf-8'))
    pipeline_layout = device.create_pipeline_layout(bind_group_layouts=[layout])
    pipelines = {
        key: device.create_compute_pipeline(layout=pipeline_layout, compute=dict(module=module, entry_point=key))
        for key in dict.fromkeys(op['entry'] for op in manifest['dispatch'])
    }
    encoder = device.create_command_encoder()
    compute = encoder.begin_compute_pass()
    for op in manifest['dispatch']:
        level = op.get('level', 0)
        compute.set_bind_group(0, groups[level])
        compute.set_pipeline(pipelines[op['entry']])
        compute.dispatch_workgroups(counts[level] if 'level' in op else n)
    compute.end()
    device.queue.submit([encoder.finish()])
    return np.frombuffer(device.queue.read_buffer(result), dtype='<f4').copy().reshape(n, 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.weights, args.output)
