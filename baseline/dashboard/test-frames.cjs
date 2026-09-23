const assert = require('node:assert/strict');
const Loader = require('./frames.js');
const Store = require('./offline-assets.js');

async function main() {
  const images = [], ready = [], failures = [], overlays = [];
  const loader = new Loader({
    timeoutMs: 30,
    createImage: () => { const image = { naturalWidth: 640, naturalHeight: 640 }; images.push(image); return image; },
    resolveSource: key => key,
    onLoading: () => {},
    onReady: (image, overlay, key) => ready.push([key, overlay]),
    onOverlay: overlay => overlays.push(overlay),
    onError: error => failures.push(error),
  });
  const first = loader.load('first', 'old-overlay');
  const staleCallback = images[0].onload;
  const second = loader.load('second', 'new-overlay');
  await staleCallback();
  images[1].onload();
  assert.equal(await first, false);
  assert.equal(await second, true);
  assert.deepEqual(ready, [['second', 'new-overlay']]);
  assert.equal(await loader.load('second', 'updated-overlay'), true);
  assert.deepEqual(overlays, ['updated-overlay']);
  const broken = loader.load('broken', 'broken-overlay');
  images.at(-1).onerror();
  assert.equal(await broken, false);
  assert.equal(loader.busy, false);
  const retry = loader.load('broken', 'retry-overlay');
  images.at(-1).onload();
  assert.equal(await retry, true);
  const timedOut = loader.load('timeout', 'timeout-overlay');
  assert.equal(await timedOut, false);
  assert.equal(loader.busy, false);
  const wrongSize = loader.load('size', 'size-overlay');
  images.at(-1).naturalWidth = 1;
  images.at(-1).onload();
  assert.equal(await wrongSize, false);
  const decodeError = loader.load('decode', 'decode-overlay');
  images.at(-1).decode = async () => { throw Error('invalid'); };
  await images.at(-1).onload();
  assert.equal(await decodeError, false);
  assert.equal(failures.length, 4);

  const source = Buffer.from([255, 216, 0, 128, 255, 217]);
  const frames = Object.fromEntries(Array.from({ length: 30 }, (_, i) => [String(i), 'data:image/jpeg;base64,' + source.toString('base64')]));
  const revoked = [], decoded = [];
  const store = new Store(frames, { makeUrl: bytes => { assert.deepEqual(Buffer.from(bytes), source); decoded.push(bytes); return 'blob:' + decoded.length; }, revoke: url => revoked.push(url) });
  for (let i = 0; i < 30; i++) store.resolve(String(i));
  assert.equal(store.cache.size, 21);
  assert.equal(revoked.length, 9);
  const cached = store.resolve('29');
  assert.equal(store.resolve('29'), cached);
  assert.equal(decoded.length, 30);
  assert.throws(() => store.resolve('missing'), /Missing embedded frame/);
  store.clear();
  assert.equal(store.cache.size, 0);
  assert.equal(revoked.length, 30);
  console.log(JSON.stringify({ passed: true, checks: ['stale load cancellation', 'atomic image and overlay', 'same-frame overlay update', 'failure then retry', 'timeout exits busy state', 'wrong dimensions', 'decode failure', 'lossless embedded bytes', 'bounded LRU and cleanup', 'missing embedded frame'] }));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
