// sim3d.wgsl prefixes WIDTH, layer offsets and LEVELS for a specific WaterOptimizer.
// One workgroup owns a particle or cell. Its lanes span the latent channels.
struct Level {
    norm1: u32,
    projection: u32,
    norm2: u32,
    expand: u32,
    contract: u32,
    back: u32,
}

struct Cells {
    shape: vec3u,
    level: u32,
    // C+1 prefix offsets, then N particle indices grouped by cell.
    list: array<u32>,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> features: array<f32>;
@group(0) @binding(2) var<storage, read> cells: Cells;
@group(0) @binding(3) var<storage, read_write> nodes: array<f32>;
@group(0) @binding(4) var<storage, read_write> coarse: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> hidden: array<f32, WIDTH>;
var<workgroup> wide: array<f32, 4u * WIDTH>;

fn share(lane: u32, value: f32) {
    // No lane may overwrite hidden until all lanes have finished reading it.
    workgroupBarrier();
    hidden[lane] = value;
    workgroupBarrier();
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

// GELU = x * normal_cdf(x). Approximate the normal tail (Abramowitz & Stegun 26.2.17).
fn gelu(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.2316419 * abs(x));
    let poly = (((1.330274429 * t - 1.821255978) * t + 1.781477937) * t - 0.356563782) * t + 0.319381530;
    let tail = 0.3989422804 * exp(-0.5 * x * x) * t * poly;
    return x * select(tail, 1.0 - tail, x >= 0.0);
}

// PyTorch Linear stores a row-major [outputs, WIDTH] matrix followed by its bias.
fn linear(base: u32, row: u32, outputs: u32) -> f32 {
    var v = weights[base + outputs * WIDTH + row];
    for (var k = 0u; k < WIDTH; k++) {
        v += weights[base + row * WIDTH + k] * hidden[k];
    }
    return v;
}

fn layer_norm(base: u32, lane: u32) -> f32 {
    var mean = 0.0;
    for (var k = 0u; k < WIDTH; k++) { mean += hidden[k]; }
    mean /= f32(WIDTH);
    var variance = 0.0;
    for (var k = 0u; k < WIDTH; k++) {
        let d = hidden[k] - mean;
        variance += d * d;
    }
    let x = (hidden[lane] - mean) * inverseSqrt(variance / f32(WIDTH) + 1e-5);
    return x * weights[base + lane] + weights[base + WIDTH + lane];
}

@compute @workgroup_size(WIDTH)
fn encode(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    var v = weights[ENC_IN + WIDTH * 12u + lane];
    for (var k = 0u; k < 12u; k++) {
        v += weights[ENC_IN + lane * 12u + k] * features[id.x * 12u + k];
    }
    share(lane, v * sigmoid(v));
    nodes[id.x * WIDTH + lane] = linear(ENC_OUT, lane, WIDTH);
}

fn cell_count() -> u32 {
    return cells.shape.x * cells.shape.y * cells.shape.z;
}

@compute @workgroup_size(WIDTH)
fn pool(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let count = cell_count();
    let first = cells.list[id.x];
    let end = cells.list[id.x + 1u];
    var sum = 0.0;
    for (var p = first; p < end; p++) {
        let particle = cells.list[count + 1u + p];
        sum += nodes[particle * WIDTH + lane];
    }
    let avg = sum / f32(max(1u, end - first));
    share(lane, avg);
    coarse[id.x * WIDTH + lane] = avg;
    coarse[(count + id.x) * WIDTH + lane] = layer_norm(LEVELS[cells.level].norm1, lane);
}

// avg_pool3d includes empty cells and excludes padding outside the domain.
fn neighbours(cell: u32, lane: u32) -> f32 {
    let n = cells.shape;
    let x = cell / (n.y * n.z);
    let y = (cell / n.z) % n.y;
    let z = cell % n.z;
    let lo = max(vec3u(1u), vec3u(x, y, z)) - vec3u(1u);
    let hi = min(n, vec3u(x, y, z) + vec3u(2u));
    var sum = 0.0;
    for (var i = lo.x; i < hi.x; i++) {
        for (var j = lo.y; j < hi.y; j++) {
            for (var k = lo.z; k < hi.z; k++) {
                let other = (i * n.y + j) * n.z + k;
                sum += coarse[(cell_count() + other) * WIDTH + lane];
            }
        }
    }
    let extent = hi - lo;
    return sum / f32(extent.x * extent.y * extent.z);
}

@compute @workgroup_size(WIDTH)
fn graph(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let level = LEVELS[cells.level];
    share(lane, neighbours(id.x, lane));
    let x = coarse[id.x * WIDTH + lane] + linear(level.projection, lane, WIDTH);
    share(lane, x);
    share(lane, layer_norm(level.norm2, lane));
    for (var k = lane; k < 4u * WIDTH; k += WIDTH) {
        wide[k] = gelu(linear(level.expand, k, 4u * WIDTH));
    }
    workgroupBarrier();
    var residual = weights[level.contract + WIDTH * 4u * WIDTH + lane];
    for (var k = 0u; k < 4u * WIDTH; k++) {
        residual += weights[level.contract + lane * 4u * WIDTH + k] * wide[k];
    }
    share(lane, x + residual);
    let delta = linear(level.back, lane, WIDTH);
    for (var p = cells.list[id.x]; p < cells.list[id.x + 1u]; p++) {
        let particle = cells.list[cell_count() + 1u + p];
        nodes[particle * WIDTH + lane] += delta;
    }
}

@compute @workgroup_size(WIDTH)
fn decode(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    share(lane, nodes[id.x * WIDTH + lane]);
    share(lane, layer_norm(HEAD_NORM, lane));
    let v = linear(HEAD_IN, lane, WIDTH);
    share(lane, v * sigmoid(v));
    if (lane < 2u) {
        output[id.x * 2u + lane] = sigmoid(linear(HEAD_OUT, lane, 2u));
    }
}
