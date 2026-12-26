// Runs the trained network away from the page, so the page never freezes. Nothing is sent anywhere.
import * as ort from './vendor/ort.wasm.bundle.min.mjs';

let session;

async function read(url, onBytes) {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`Could not load ${url}`);
  const chunks = [], reader = reply.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); onBytes(value.length);
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

async function load() {
  const reply = await fetch('./model/model.json');
  if (!reply.ok) throw new Error('The trained model is not on this site yet.');
  const info = await reply.json();
  let got = 0;
  const count = n => postMessage({ type: 'progress', got: got += n, total: info.bytes + 14848852 });
  const [engine, ...parts] = await Promise.all(
    ['./vendor/ort-wasm-simd-threaded.wasm', ...info.parts.map(p => './model/' + p)].map(u => read(u, count)));
  const model = new Uint8Array(info.bytes);
  let at = 0;
  for (const p of parts) { model.set(p, at); at += p.length; }
  if (at !== info.bytes) throw new Error('The model download was incomplete.');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = engine.buffer;
  session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
}

let loading;
onmessage = async ({ data }) => {
  try {
    await (loading ??= load());
    if (data.type === 'load') return postMessage({ type: 'ready' });
    const run = async male => (await session.run({
      image: new ort.Tensor('float32', data.pixels, [1, 1, 512, 512]),
      male: new ort.Tensor('float32', Float32Array.of(male), [1]),
    })).months.data[0];
    postMessage({ type: 'answer', id: data.id, months: await run(data.sex === 'boy' ? 1 : 0) });
  } catch (error) {
    if (!session) loading = undefined; // allow another try
    postMessage({ type: 'error', id: data.id, message: String(error.message || error) });
  }
};
