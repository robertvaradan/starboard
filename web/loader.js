// Starts a starboard game on a web page: downloads the game and its files
// all at once with one progress bar, keeps them in the browser between
// visits, and runs the game. tools/build-web.sh copies this file beside the
// page as starboard-loader.js and writes the build.json it reads.
//
//   <script type="module">
//     import { start } from "./starboard-loader.js";
//     start({ cache: "my-game" });
//   </script>
//
// The page needs the elements shell::show_progress and shell::run use: a
// progress bar (`id="bar"`, filled from its --done and --seconds CSS
// properties and labelled by data-label) and a status line (`id="status"`).
//
// build.json lists every file to download, gzipped or not, with its size
// and a hash of its contents. It is read on every visit; the files are kept
// in the Cache API under path?v=hash, and any the build no longer lists are
// dropped. So a second visit downloads nothing, a new build fetches only the
// files that changed, and the ordinary HTTP cache can't hand back an old copy,
// since each version of a file has its own address. Without the Cache API
// (plain http to another machine) everything is simply downloaded.
//
// The game's other files reach it through window.starboardFiles, a promise
// of their bytes by path without ".gz"; shell::page_files reads it.

/**
 * @param {object} options
 * @param {string} options.cache Name of the Cache API cache, one per game.
 * @param {number} [options.share] How much of the bar the downloads fill (0 to 1).
 * @param {(line: string) => void} [options.log] Where to report each file's source.
 */
export async function start({ cache: name, share = 0.6, log = (line) => console.log(line) }) {
  const status = document.getElementById("status");
  const bar = document.getElementById("bar");
  const show = (done) => {
    if (!bar) return;
    bar.style.setProperty("--done", done);
    bar.style.setProperty("--seconds", "0.2s");
    bar.dataset.label = "Downloading";
  };
  if (!navigator.gpu) {
    status.textContent = "This browser has no WebGPU.\nTry a recent Chrome, Edge, Safari or Firefox.";
    return;
  }
  try {
    const manifest = await (await fetch("build.json", { cache: "no-cache" })).json();
    log(`build ${manifest.build}`);
    const address = ([path, , hash]) => new URL(`${path}?v=${hash}`, location.href).href;
    const cache = await openCache(name, manifest.files.map(address), log);
    const total = manifest.files.reduce((sum, [, bytes]) => sum + bytes, 0);
    let received = 0;
    // A file from the cache, or else the network; unpacked if it is still
    // gzipped (a server may unpack it itself).
    const download = async (file) => {
      const [path] = file;
      const url = address(file);
      let response = cache && (await cache.match(url));
      log(`${response ? "cached" : "download"} ${path}`);
      if (!response) {
        response = await fetch(url);
        if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
        if (cache) cache.put(url, response.clone()).catch((e) => log(`not cached ${path}: ${e}`));
      }
      const reader = response.body.getReader();
      const chunks = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        if (total) show(share * Math.min(1, received / total));
      }
      let blob = new Blob(chunks);
      const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
      if (head[0] === 0x1f && head[1] === 0x8b) {
        blob = await new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).blob();
      }
      return blob;
    };
    const isGlue = ([path]) => path === manifest.glue;
    const isWasm = ([path]) => path === manifest.wasm;
    // A file that fails to download is left out; the game decides what that means.
    window.starboardFiles = Promise.all(
      manifest.files.filter((f) => !isGlue(f) && !isWasm(f)).map((f) =>
        download(f).then(
          async (blob) => [f[0].replace(/\.gz$/, ""), new Uint8Array(await blob.arrayBuffer())],
          (e) => { log(`missing ${f[0]}: ${e}`); return [f[0], null]; },
        )),
    ).then((entries) => Object.fromEntries(entries.filter(([, bytes]) => bytes)));
    // The JavaScript half comes from the same cache as the wasm, so the two
    // always belong to the same build.
    const [glue, wasm] = await Promise.all([
      download(manifest.files.find(isGlue)),
      download(manifest.files.find(isWasm)),
    ]);
    const game = await import(URL.createObjectURL(new Blob([glue], { type: "text/javascript" })));
    await game.default({ module_or_path: await wasm.arrayBuffer() });
  } catch (e) {
    status.textContent = String(e);
  }
}

async function openCache(name, wanted, log) {
  if (!window.caches) return null;
  try {
    const cache = await caches.open(name);
    const keep = new Set(wanted);
    for (const request of await cache.keys()) {
      if (!keep.has(request.url)) await cache.delete(request);
    }
    return cache;
  } catch (e) {
    log(`cache unavailable: ${e}`);
    return null;
  }
}
