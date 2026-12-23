// Runs forja away from the page, which would freeze while the CPU computes.
globalThis.forjaPost = (kind, text) => postMessage({ kind, text });

const fetchBytes = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
const FILES = {
  mnist: [
    "data/train-images-idx3-ubyte",
    "data/train-labels-idx1-ubyte",
    "data/t10k-images-idx3-ubyte",
    "data/t10k-labels-idx1-ubyte",
    "reference.safetensors",
  ],
  ops: ["fixtures/torch.safetensors", "fixtures/torch_ops.safetensors", "fixtures/torch_tensor.safetensors", "fixtures/torch_loss.safetensors", "fixtures/ggml.safetensors"],
};

onmessage = async ({ data: { task, device, first } }) => {
  try {
    const forja = await import("./web.js");
    const files = await Promise.all(FILES[task].map(fetchBytes));
    await forja.default();
    if (task === "mnist") {
      forjaPost("done", await forja.mnist(device, ...files));
    } else {
      await forja.ops(device, ...files, first);
      forjaPost("done", "{}");
    }
  } catch (e) {
    forjaPost("error", String(e));
  }
};
