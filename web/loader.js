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
//
// Every English text the player can be shown can be replaced with start's
// `text`. The loader puts the result in window.starboardText, where the wasm
// reads it.

// The English defaults, one `key: "value",` per line in JSON's string syntax:
// a test compares them with those in src/text.rs.
const TEXT = {
  downloading: "Downloading",
  noWebGpu: "This browser has no WebGPU.\nTry a recent Chrome, Edge, Safari or Firefox.",
  loadFailed: "{error}",
  noGraphics: "{error}",
  downloadFailed: "{error}",
  errorName: "Error",
  fileFailed: "{path}: HTTP {status}",
  noCanvas: "The page has no canvas for the game",
  storageFull: "Storage is full",
  writeStopped: "The browser stopped the write",
  noStorage: "This browser keeps no IndexedDB, so nothing can be saved",
  storageOpenFailed: "Cannot open this browser's storage",
};

// Puts each {name} in `values` into the template, in one pass, so a value
// holding braces stays as it is.
const fill = (template, values) =>
  template.replace(/\{(\w+)\}/g, (all, name) => (Object.hasOwn(values, name) ? String(values[name]) : all));

/**
 * @param {object} options
 * @param {string} options.cache Name of the Cache API cache, one per game.
 * @param {number} [options.share] How much of the bar the downloads fill (0 to 1).
 * @param {(line: string) => void} [options.log] Where to report each file's source.
 * @param {Partial<typeof TEXT>} [options.text] The player's wording, by the keys
 *   of TEXT above; what is left out stays English. {error}, {path} and {status}
 *   are filled in where a text has them. Keys it doesn't know and values that aren't strings are ignored.
 */
export async function start({ cache: name, share = 0.6, log = (line) => console.log(line), text }) {
  const words = { ...TEXT };
  for (const key of Object.keys(TEXT)) {
    if (typeof text?.[key] === "string") words[key] = text[key];
  }
  window.starboardText = words;
  const status = document.getElementById("status");
  const bar = document.getElementById("bar");
  // Replaces the English the page's own markup may start the bar with.
  if (bar && typeof text?.downloading === "string") bar.dataset.label = words.downloading;
  const show = (done) => {
    if (!bar) return;
    bar.style.setProperty("--done", done);
    bar.style.setProperty("--seconds", "0.2s");
    bar.dataset.label = words.downloading;
  };
  if (!navigator.gpu) {
    status.textContent = words.noWebGpu;
    return;
  }
  // What fetch or reading its body throws when no answer arrives, as opposed to
  // an HTTP error status. Worded by downloadFailed, not loadFailed.
  const unreached = new Set();
  const network = (work) =>
    work.catch((e) => {
      if (e instanceof TypeError) unreached.add(e);
      throw e;
    });
  try {
    const answer = await network(fetch("build.json", { cache: "no-cache" }));
    const manifest = await network(answer.json());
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
        response = await network(fetch(url));
        if (!response.ok) {
          const failure = new Error(fill(words.fileFailed, { path, status: response.status }));
          failure.name = words.errorName;
          throw failure;
        }
        if (cache) cache.put(url, response.clone()).catch((e) => log(`not cached ${path}: ${e}`));
      }
      const reader = response.body.getReader();
      const chunks = [];
      for (;;) {
        const { done, value } = await network(reader.read());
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
    const template = unreached.has(e) ? words.downloadFailed : words.loadFailed;
    status.textContent = fill(template, { error: String(e) });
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
