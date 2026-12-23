// Runs examples/classify in a browser and compares its devices with the native CPU.
//
//   node scripts/browser_classify.mjs IMAGE.rgb WEIGHTS.safetensors... -- BROWSER [arguments]
//
// It builds the example natively and for wasm32, serves a page, starts the browser on it and waits
// for the logits. Exits with 1 if a device disagrees with the native CPU, or if WebGL 2 is missing.
// `WASM_BINDGEN` names the wasm-bindgen program, whose version must be the one in Cargo.lock, and
// `DEVICES` the devices to run, by default `cpu,webgl`.
import { execFileSync, spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { basename, extname, join } from 'node:path';

const split = process.argv.indexOf('--');
const [image, ...weights] = process.argv.slice(2, split);
const [browser, ...browserArgs] = process.argv.slice(split + 1);
if (split < 0 || !weights.length || !browser) {
  console.error('usage: browser_classify.mjs IMAGE.rgb WEIGHTS.safetensors... -- BROWSER [arguments]');
  process.exit(2);
}
const devices = (process.env.DEVICES ?? 'cpu,webgl').split(',');
const LIMIT = 1e-5; // Relative to the largest logit.
const root = join(import.meta.dirname, '..');
const target = process.env.CARGO_TARGET_DIR ?? join(root, 'target');
const work = mkdtempSync(join(tmpdir(), 'forja-web-'));

const cargo = (args, env = {}) =>
  execFileSync('cargo', ['build', '--release', '--example', 'classify', '--no-default-features', ...args], {
    cwd: root,
    stdio: 'inherit',
    env: { ...process.env, ...env },
  });
cargo([]);
cargo(['--features', 'webgl', '--target', 'wasm32-unknown-unknown'], { RUSTFLAGS: '-C target-feature=+simd128' });
const wasm = join(target, 'wasm32-unknown-unknown/release/examples/classify.wasm');
execFileSync(process.env.WASM_BINDGEN ?? 'wasm-bindgen', ['--target', 'web', '--out-dir', work, wasm], { stdio: 'inherit' });

const models = weights.map((path) => {
  const file = join(work, 'logits');
  const text = execFileSync(join(target, 'release/examples/classify'), [path, image, 'cpu', file], { encoding: 'utf8' });
  const bytes = readFileSync(file);
  return { path, name: basename(path), text: text.split('\n')[0], want: new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4) };
});

const page = `<!doctype html><title>forja</title><script type="module">
const post = (what) => fetch('/result', { method: 'POST', body: JSON.stringify(what) });
try {
  const { default: init, Classifier } = await import('/classify.js');
  await init();
  const bytes = async (url) => new Uint8Array(await (await fetch(url)).arrayBuffer());
  const image = await bytes('/image');
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  const results = [];
  for (let m = 0; m < ${models.length}; m++) {
    const weights = await bytes('/weights/' + m);
    for (const id of ${JSON.stringify(devices)}) {
      const model = new Classifier(weights, id);
      let start = performance.now();
      const logits = model.run(image);
      const first = performance.now() - start;
      const times = [];
      for (let i = 0; i < 20; i++) {
        start = performance.now();
        model.run(image);
        times.push(performance.now() - start);
      }
      times.sort((a, b) => a - b);
      results.push({ m, id, device: model.device(), first, best: times[0], median: times[10], logits: [...logits] });
      model.free();
    }
  }
  await post({ agent: navigator.userAgent, webgpu: !!adapter, results });
} catch (e) {
  await post({ error: String(e?.stack ?? e) });
}
</script>`;

const types = { '.js': 'text/javascript', '.wasm': 'application/wasm' };
const report = Promise.withResolvers();
const server = createServer((req, res) => {
  const send = (type, body) => res.writeHead(200, { 'content-type': type }).end(body);
  if (req.url === '/result') {
    let body = '';
    req.on('data', (d) => (body += d)).on('end', () => (res.end(), report.resolve(JSON.parse(body))));
  } else if (req.url === '/') send('text/html', page);
  else if (req.url === '/image') send('application/octet-stream', readFileSync(image));
  else if (req.url.startsWith('/weights/')) send('application/octet-stream', readFileSync(weights[+req.url.slice(9)]));
  else if (/^\/classify[\w.]*$/.test(req.url)) send(types[extname(req.url)] ?? 'text/plain', readFileSync(join(work, req.url)));
  else res.writeHead(404).end();
});
server.listen(0, '127.0.0.1');
await new Promise((done) => server.on('listening', done));

const url = `http://127.0.0.1:${server.address().port}/`;
const child = spawn(browser, [...browserArgs, url], { stdio: 'ignore', detached: true });
child.on('error', (e) => report.reject(e));
const timer = setTimeout(() => report.reject(new Error('the browser did not answer in 5 minutes')), 300_000);
let failed = false;
try {
  const { error, agent, webgpu, results } = await report.promise;
  if (error) throw new Error(error);
  console.log(`${agent}\nWebGPU: ${webgpu ? 'yes' : 'no'}`);
  for (const [m, model] of models.entries()) {
    console.log(`\n${model.name}\n  native ${model.text}`);
    for (const r of results.filter((r) => r.m === m)) {
      const scale = Math.max(...model.want.map(Math.abs));
      const diff = Math.max(...r.logits.map((v, i) => Math.abs(v - model.want[i]))) / scale;
      const ok = r.logits.length === model.want.length && diff <= LIMIT;
      failed ||= !ok;
      console.log(
        `  ${r.device}: best ${r.best.toFixed(1)} ms, median ${r.median.toFixed(1)}, first ${r.first.toFixed(0)}; ` +
          `difference ${diff.toExponential(1)} ${ok ? 'ok' : 'FAILED'}`,
      );
    }
  }
} catch (e) {
  failed = true;
  console.error(String(e?.stack ?? e));
}
clearTimeout(timer);
try {
  process.kill(-child.pid);
} catch {}
server.close();
server.closeAllConnections();
rmSync(work, { recursive: true, force: true });
process.exit(failed ? 1 : 0);
