"""Test the wording a page can give the loading path (web/loader.js,
starboard::shell and starboard::fs) in a real browser, with and without it.

Needs what tools/test_web_storage.py needs. Headless, a fresh profile for each
check.
"""
import argparse
import functools
import hashlib
import http.server
import json
import shutil
import sys
import threading

from playwright.sync_api import sync_playwright

from test_web_storage import ROOT, Quiet, build, until

PAGE = """<!doctype html><meta charset="utf-8"><title>starboard text test</title>
<div id="status"></div><div id="bar" data-label="page's own"><div></div></div>
<script type="module">
import { start } from "./starboard-loader.js";
if (new URLSearchParams(location.search).has("canvas")) {
  document.body.insertAdjacentHTML("beforeend", '<canvas id="game"></canvas>');
}
await start({ cache: "starboard-text-test", ...(window.wording && { text: window.wording }) });
window.started = true;
</script>"""
# The wasm without the loader: its files only, worded by window.starboardText.
STORAGE = """<!doctype html><meta charset="utf-8"><title>starboard text test</title>
<script type="module">
import init, * as fs from "./web_text.js";
await init();
window.fs = fs;
window.mounted = await fs.mount("starboard-text-test").then(() => "", (e) => e);
</script>"""
FRENCH = {
    "downloading": "Téléchargement",
    "noWebGpu": "Pas de WebGPU.\nEssayez un navigateur récent.",
    "loadFailed": "Échec : {error}",
    "noGraphics": "Pas d'affichage : {error}",
    "downloadFailed": "Réseau : {error}",
    "errorName": "Erreur",
    "fileFailed": "{path} : erreur HTTP {status}",
    "noCanvas": "La page n'a pas de canevas",
    "storageFull": "Stockage plein",
    "writeStopped": "Le navigateur a interrompu l'écriture",
    "noStorage": "Ce navigateur n'a pas IndexedDB",
    "storageOpenFailed": "Impossible d'ouvrir le stockage",
}
# Templates with their placeholders left out.
BARE = {key: f"bare {key}" for key in ("loadFailed", "noGraphics", "downloadFailed", "fileFailed")}
NO_WEBGPU = 'Object.defineProperty(Navigator.prototype, "gpu", {get: () => undefined});'
NO_SURFACE = "HTMLCanvasElement.prototype.getContext = () => null;"
NO_INDEXEDDB = 'Object.defineProperty(window, "indexedDB", {get: () => null});'


def publish(out):
    """Puts the loader beside the wasm, with the build.json it reads."""
    shutil.copy(ROOT / "web/loader.js", out / "starboard-loader.js")
    files = []
    for name in ("web_text.js", "web_text_bg.wasm"):
        data = (out / name).read_bytes()
        files.append([name, len(data), hashlib.sha256(data).hexdigest()[:16]])
    manifest = {"build": "test", "glue": "web_text.js", "wasm": "web_text_bg.wasm", "files": files}
    (out / "build.json").write_text(json.dumps(manifest), encoding="utf-8")
    (out / "storage.html").write_text(STORAGE, encoding="utf-8")


class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A page closed while still being answered.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class Checks:
    def __init__(self, browser, origin):
        self.browser, self.origin = browser, origin

    def open(self, path, scripts=(), routes=()):
        context = self.browser.new_context()
        page = context.new_page()
        for script in scripts:
            page.add_init_script(script)
        for pattern, handle in routes:
            page.route(pattern, handle)
        page.goto(self.origin + path)
        return page

    def status(self, query="", text=None, scripts=(), routes=()):
        """What the loader page ends up showing: its status line and bar label."""
        if text is not None:
            scripts = [f"window.wording = {json.dumps(text)};", *scripts]
        page = self.open("/index.html" + query, scripts, routes)
        element = page.locator("#status")
        until("a status line", lambda: element.text_content(), 60)
        shown = element.text_content(), page.locator("#bar").get_attribute("data-label")
        page.context.close()
        return shown


def expect(what, got, wanted):
    assert got == wanted, f"{what}: {got!r}, not {wanted!r}"
    print(f"ok: {what}: {got!r}")


def check_loading(checks):
    missing = lambda route: route.fulfill(status=404, body="")
    offline = lambda route: route.abort()
    glue, wasm, manifest = "**/web_text.js?*", "**/web_text_bg.wasm?*", "**/build.json"
    fetch = "TypeError: Failed to fetch"

    # Without `text`, exactly the English from before there was one.
    shown, label = checks.status(scripts=[NO_WEBGPU])
    expect("no WebGPU", shown, "This browser has no WebGPU.\nTry a recent Chrome, Edge, Safari or Firefox.")
    expect("the page's own label is left alone", label, "page's own")
    shown, label = checks.status()
    expect("no canvas", shown, "The page has no canvas for the game")
    expect("the bar", label, "Downloading")
    expect("a failed start", checks.status("?fail=boom")[0], "boom")
    expect("a missing file", checks.status(routes=[(glue, missing)])[0], "Error: web_text.js: HTTP 404")
    expect("no network for build.json", checks.status(routes=[(manifest, offline)])[0], fetch)
    expect("no network for a file", checks.status(routes=[(wasm, offline)])[0], fetch)
    shown = checks.status("?canvas", scripts=[NO_SURFACE])[0]
    assert shown.startswith('JsValue("failed to create wgpu surface: '), shown
    print(f"ok: no graphics: {shown!r}")
    detail = shown

    # With it.
    shown, label = checks.status(text=FRENCH, scripts=[NO_WEBGPU])
    expect("fr: no WebGPU", shown, FRENCH["noWebGpu"])
    expect("fr: the label before any download", label, "Téléchargement")
    shown, label = checks.status(text=FRENCH)
    expect("fr: no canvas", shown, "Échec : La page n'a pas de canevas")
    expect("fr: the bar", label, "Téléchargement")
    expect("fr: a failed start", checks.status("?fail=boom", FRENCH)[0], "Échec : boom")
    expect("fr: a missing file", checks.status(text=FRENCH, routes=[(glue, missing)])[0],
           "Échec : Erreur: web_text.js : erreur HTTP 404")
    expect("fr: no network for build.json", checks.status(text=FRENCH, routes=[(manifest, offline)])[0],
           f"Réseau : {fetch}")
    expect("fr: no network for a file", checks.status(text=FRENCH, routes=[(wasm, offline)])[0],
           f"Réseau : {fetch}")
    expect("fr: no graphics", checks.status("?canvas", FRENCH, [NO_SURFACE])[0], f"Pas d'affichage : {detail}")

    # Without the placeholders there is no detail, and nothing else changes.
    expect("bare loadFailed", checks.status("?fail=boom", BARE)[0], "bare loadFailed")
    expect("bare noGraphics", checks.status("?canvas", BARE, [NO_SURFACE])[0], "bare noGraphics")
    expect("bare downloadFailed", checks.status(text=BARE, routes=[(manifest, offline)])[0], "bare downloadFailed")
    expect("bare fileFailed", checks.status(text={"fileFailed": "bare fileFailed"}, routes=[(glue, missing)])[0],
           "Error: bare fileFailed")

    # What isn't a known key with a string is ignored.
    page = checks.open("/index.html", ['window.wording = {noCanvas: 5, loadFailed: null, nonsense: "x"};'])
    until("a status line", lambda: page.locator("#status").text_content(), 60)
    expect("unusable values", page.locator("#status").text_content(), "The page has no canvas for the game")
    expect("unknown keys", page.evaluate("'nonsense' in window.starboardText"), False)
    page.context.close()


def check_storage(checks, words):
    """The wasm's storage messages, with `words` set by the page itself."""
    english = {
        "storageFull": "Storage is full",
        "writeStopped": "The browser stopped the write",
        "noStorage": "This browser keeps no IndexedDB, so nothing can be saved",
        "storageOpenFailed": "Cannot open this browser's storage",
    }
    wanted = {**english, **(words or {})}
    name = "fr" if words else "en"
    scripts = [f"window.starboardText = {json.dumps(words)};"] if words else []

    page = checks.open("/storage.html", [*scripts, NO_INDEXEDDB])
    page.wait_for_function("window.mounted !== undefined")
    expect(f"{name}: no IndexedDB", page.evaluate("window.mounted"),
           f"{wanted['storageOpenFailed']}: {wanted['noStorage']}")
    page.context.close()

    context = checks.browser.new_context()
    page = context.new_page()
    for script in scripts:
        page.add_init_script(script)
    storage = context.new_cdp_session(page)
    # Before the page first uses its storage; see test_web_storage.py.
    storage.send("Storage.overrideQuotaForOrigin", {"origin": checks.origin, "quotaSize": 500_000})
    page.goto(checks.origin + "/storage.html")
    page.wait_for_function("window.mounted === ''")
    error = lambda: page.evaluate("window.fs.save_error() ?? null")
    page.evaluate("""() => {
      const bytes = new Uint8Array(2_000_000);
      for (let at = 0; at < bytes.length; at += 65536) crypto.getRandomValues(bytes.subarray(at, at + 65536));
      window.fs.write("/big", bytes);
    }""")
    expect(f"{name}: a full store", until("the failure", error), wanted["storageFull"])
    storage.send("Storage.overrideQuotaForOrigin", {"origin": checks.origin})
    until("the retry", lambda: error() is None, 40)
    page.evaluate("""() => {
      IDBTransaction.prototype.commit = function () { this.abort(); };
      window.fs.write("/small", new Uint8Array(1));
    }""")
    expect(f"{name}: a stopped write", until("the failure", error), wanted["writeStopped"])
    # The page never gets to store it; closing without beforeunload.
    context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="chromium", help="Playwright browser channel, such as chrome")
    args = parser.parse_args()
    web = build("web_text", PAGE)
    publish(web)
    server = Server(("127.0.0.1", 0), functools.partial(Quiet, directory=web))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        checks = Checks(browser, f"http://127.0.0.1:{server.server_port}")
        check_loading(checks)
        check_storage(checks, None)
        check_storage(checks, FRENCH)
        print(f"Loading wording passed in {args.channel} {browser.version}.")
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
