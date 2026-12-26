// Node 22+, BROWSER should point to a Chromium executable. See results/tank3d_local.md.
// Only the stock simulation compute pass is encoded. No canvas or renderer.
import { spawn } from "node:child_process";
import { globSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";

async function benchmark() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter || adapter.info.vendor !== "nvidia")
    throw new Error("Expected NVIDIA WebGPU hardware, got " + adapter?.info.vendor);
  const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
  let failure;
  device.onuncapturederror = (e) => { failure = e.error; };
  device.lost.then((e) => { failure = new Error("WebGPU device lost " + e.message); });
  const warmup = 30, frames = 120, batch = 10;
  const timings = device.createQuerySet({ type: "timestamp", count: 2 * frames });
  const size = frames * 16;
  const resolve = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const rows = [];
  for (const mode of ["flip", "apic", "pbf"]) {
    const pbf = mode === "pbf";
    const { Sim } = await import(pbf ? "/tank3d.js" : "/tank3d_flip.js");
    const shader = await (await fetch(pbf ? "/pbf3d.wgsl" : "/flip3d.wgsl")).text();
    for (const target of [20000, 50000]) {
      const sim = await new Sim(device, shader, target, pbf ? {} : { mode }).compile();
      sim.poke([0.2, 0.2, 0.21], 0.12, [1, 0, 0], 1, 0, 3);
      const wall = [];
      for (let start = -warmup; start < frames; start += batch) {
        const t = performance.now();
        for (let i = start; i < start + batch; ++i) {
          const encoder = device.createCommandEncoder();
          sim.encode(encoder, i < 0 ? undefined : {
            querySet: timings, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1,
          });
          device.queue.submit([encoder.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
        if (failure) throw failure;
        if (start >= 0) wall.push((performance.now() - t) / batch);
      }
      const enc = device.createCommandEncoder();
      enc.resolveQuerySet(timings, 0, 2 * frames, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, read, 0, size);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const ts = new BigUint64Array(read.getMappedRange());
      const gpu = Array.from({ length: frames }, (_, i) => Number(ts[2*i + 1] - ts[2*i]) / 1e6);
      read.unmap();
      const data = pbf ? Object.values(await sim.probeEnds()) : await sim.particles();
      if (failure) throw failure;
      if (!data.every(Number.isFinite) || !gpu.every(t => t > 0)) throw new Error("Invalid state or GPU timing");
      gpu.sort((a, b) => a - b);
      const { substeps, iterations } = sim.opts;
      const mid = frames / 2;
      rows.push({ mode, target, particles: sim.n, substeps, iterations,
        gpuMedianMs: (gpu[mid - 1] + gpu[mid]) / 2, gpuP95Ms: gpu[Math.ceil(frames * 0.95) - 1],
        wallMeanMs: wall.reduce((a, b) => a + b, 0) / wall.length });
      sim.destroy();
    }
  }
  device.destroy();
  return { browser: navigator.userAgent, gpu: adapter.info.architecture, warmup, frames, batch, rows };
}

// Serve only the simulation sources on loopback, suppressing the PBF UI entry point in memory.
const files = new Map();
for (const file of ["tank3d.js", "tank3d_flip.js", "shaders/pbf3d.wgsl", "shaders/flip3d.wgsl"]) {
  let source = readFileSync(new URL("../webgpu/" + file, import.meta.url), "utf8");
  if (file === "tank3d.js") source = source.split("\nmain().catch(")[0];
  files.set("/" + file.split("/").pop(), source);
}
const exe = process.env.BROWSER || globSync("chromium-*/chrome-win64/chrome.exe", {
  cwd: join(process.env.LOCALAPPDATA || "", "ms-playwright"),
}).sort().at(-1);
if (!exe) throw new Error("Set BROWSER to the full path of a Chromium executable");
const browserPath = process.env.BROWSER || join(process.env.LOCALAPPDATA, "ms-playwright", exe);
const { promise, resolve, reject } = Promise.withResolvers();
const server = createServer(async (req, res) => {
  if (req.url === "/" && req.method === "GET") {
    res.setHeader("Content-Type", "text/html");
    res.end(`<script type="module">
      const send = result => fetch("/results", { method: "POST", body: JSON.stringify(result) });
      (${benchmark})().then(send, e => send({ error: String(e), stack: e.stack }));
    </script>`);
  } else if (files.has(req.url)) {
    res.setHeader("Content-Type", "text/javascript");
    res.end(files.get(req.url));
  } else if (req.url === "/results" && req.method === "POST") {
    let data = "";
    for await (const chunk of req) data += chunk;
    res.end();
    resolve(data);
  } else res.writeHead(404).end();
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
const profile = mkdtempSync(join(tmpdir(), "nefo-tank-"));
const browser = spawn(browserPath, ["--headless=new", "--enable-gpu", "--use-angle=d3d11", "--no-first-run",
  "--force_high_performance_gpu",
  "--disable-sync", "--disable-background-networking", "--disable-component-update", "--disable-extensions",
  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--user-data-dir=" + profile,
  "http://127.0.0.1:" + server.address().port], { stdio: "ignore", windowsHide: true });
browser.on("error", reject);
browser.on("exit", code => reject(new Error("Browser exited " + code)));
const timeout = setTimeout(() => reject(new Error("Tank benchmark timed out")), 60000);
try {
  const result = JSON.parse(await promise);
  if (result.error) throw new Error(result.error + "\n" + result.stack);
  console.log(JSON.stringify(result, null, 2));
} finally {
  clearTimeout(timeout);
  server.close();
  server.closeAllConnections();
  if (browser.pid && browser.exitCode === null && browser.kill()) await once(browser, "exit");
  rmSync(profile, { recursive: true, force: true, maxRetries: 12, retryDelay: 100 });
}
