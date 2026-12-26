"""Test `starboard::fs` against a real IndexedDB: a full store, overlapping
writes, retries and a reload.

Run it from anywhere. Needs the wasm32-unknown-unknown target, wasm-bindgen-cli
at the version in Cargo.lock, Playwright for Python and its Chromium (or
--channel chrome for an installed Chrome). Headless, in a fresh profile.
"""
import argparse
import functools
import http.server
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DATABASE = "starboard-test"
PAGE = """<!doctype html><title>starboard storage test</title>
<script type="module">
import init, * as fs from "./web_storage.js";
await init();
await fs.mount("%s");
window.fs = fs;
</script>""" % DATABASE
# Counts the write transactions, and how many were ever under way at once.
COUNT = """
window.writes = {started: 0, open: 0, most: 0};
const transaction = IDBDatabase.prototype.transaction;
IDBDatabase.prototype.transaction = function (...args) {
  const made = transaction.apply(this, args);
  if (args[1] === "readwrite") {
    const writes = window.writes;
    writes.started++;
    writes.most = Math.max(writes.most, ++writes.open);
    const end = () => writes.open--;
    made.addEventListener("complete", end);
    made.addEventListener("abort", end);
  }
  return made;
};
window.text = (path, value) => fs.write(path, new TextEncoder().encode(value));
// Random bytes, so that the browser can't compress them into the quota.
window.big = (path) => {
  const bytes = new Uint8Array(2_000_000);
  for (let at = 0; at < bytes.length; at += 65536) crypto.getRandomValues(bytes.subarray(at, at + 65536));
  fs.write(path, bytes);
};
window.turn = () => new Promise((done) => setTimeout(done, 0));
"""
# What IndexedDB holds: a folder as null, a big file as its length.
STORED = """async () => {
  const opening = indexedDB.open("%s");
  const db = await new Promise((done, failed) => { opening.onsuccess = () => done(opening.result); opening.onerror = failed; });
  const files = db.transaction("files").objectStore("files");
  const [keys, values] = [files.getAllKeys(), files.getAll()];
  await new Promise((done) => { values.onsuccess = done; });
  db.close();
  const shown = (value) => value && (value[0].length > 100 ? value[0].length : new TextDecoder().decode(value[0]));
  return Object.fromEntries(keys.result.map((key, i) => [key, shown(values.result[i])]));
}""" % DATABASE


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm"}

    def log_message(self, *_):
        pass


def build(example="web_storage", page=PAGE):
    """Builds the example for the browser into a folder to serve, `page` in it."""
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    subprocess.run(["cargo", "build", "--locked", "--target", "wasm32-unknown-unknown",
                    "-p", "starboard", "--example", example], cwd=ROOT, check=True)
    out = target / f"{example.replace('_', '-')}-test"
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run(["wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", str(out),
                    str(target / f"wasm32-unknown-unknown/debug/examples/{example}.wasm")], check=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    return out


def until(what, check, seconds=10):
    end = time.monotonic() + seconds
    while True:
        value = check()
        if value:
            return value
        assert time.monotonic() < end, f"Timed out: {what}"
        time.sleep(.1)


def run(page, storage, origin, asked, leave):
    def js(code):
        return page.evaluate(code)

    def stored():
        return js(STORED)

    def error():
        return js("fs.save_error() ?? null")

    def holds(expected, seconds=10):
        until(f"the store to hold {expected}, it holds {stored()}", lambda: stored() == expected, seconds)

    def opened():
        page.wait_for_function("window.fs")

    # Makes every write transaction fail until mended.
    def break_writes():
        js("""() => {
          window.commit = IDBTransaction.prototype.commit;
          IDBTransaction.prototype.commit = function () { this.abort(); };
        }""")

    def mend_writes():
        js("() => { IDBTransaction.prototype.commit = window.commit; }")

    # Room for the small files only. Chrome caches an origin's quota, so the
    # limit has to be set before the page first uses its storage.
    storage.send("Storage.overrideQuotaForOrigin", {"origin": origin, "quotaSize": 500_000})
    page.goto(origin + "/index.html")
    opened()

    js("""() => { fs.create_dir("/save"); text("/save/a", "first"); }""")
    expected = {"/save": None, "/save/a": "first"}
    holds(expected)
    print("ok: a write is stored")

    js("""async () => {
      for (let i = 0; i < 30; i++) {
        text("/save/a", `${i}`);
        text(`/save/t${i}`, `${i}`);
        if (i) fs.remove_file(`/save/t${i - 1}`);
        await turn();
      }
    }""")
    expected = {"/save": None, "/save/a": "29", "/save/t29": "29"}
    holds(expected)
    assert js("writes.most") == 1 and error() is None
    print(f"ok: 30 overlapping writes, {js('writes.started')} transactions, never two at once")

    # Every transaction holding one of the files fails, as if it didn't fit,
    # and a second file is written while the first attempt is under way.
    js("""async () => {
      const {put} = IDBObjectStore.prototype;
      const {commit} = IDBTransaction.prototype;
      IDBObjectStore.prototype.put = function (value, key) {
        this.transaction.tooBig ||= key === "/save/first";
        return put.call(this, value, key);
      };
      IDBTransaction.prototype.commit = function () {
        return this.tooBig ? this.abort() : commit.call(this);
      };
      window.mend = () => {
        IDBObjectStore.prototype.put = put;
        IDBTransaction.prototype.commit = commit;
      };
      text("/save/first", "1");
      await turn();
      text("/save/second", "2");
    }""")
    time.sleep(1.5)
    assert stored() == expected, f"The later write must not land alone: {stored()}"
    js("() => mend()")
    until("the retry", lambda: error() is None, 40)
    expected |= {"/save/first": "1", "/save/second": "2"}
    holds(expected)
    print("ok: a later write never lands without an earlier failing one")

    before = js("writes.started")
    # The record of a big file is written while the file is still failing.
    js("""async () => {
      big("/save/craft");
      await turn();
      text("/save/record", "craft");
      text("/save/a", "superseded");
      fs.remove_file("/save/t29");
    }""")
    until("the full store to be reported", error)
    assert error() == "Storage is full", error()
    js("""async () => {
      text("/save/a", "latest");
      text("/save/gone", "put");
      await turn();
      fs.remove_file("/save/gone");
    }""")
    time.sleep(1)
    assert stored() == expected, f"A full store must keep nothing of the changes: {stored()}"
    print("ok: a full store keeps none of the changes, not even the small later ones")

    before = js("writes.started")
    time.sleep(8)
    idle = js("writes.started") - before
    assert 1 <= idle <= 4 and error() == "Storage is full", (idle, error())
    print(f"ok: {idle} retries in 8 idle seconds")

    leave["accept"] = False
    try:
        page.reload(timeout=3000)
    except Error:
        pass
    assert asked == ["beforeunload"], f"Leaving with unsaved changes must ask: {asked}"
    print("ok: leaving with unsaved changes asks")

    storage.send("Storage.overrideQuotaForOrigin", {"origin": origin})
    until("the retry after space frees", lambda: error() is None, 40)
    expected = {"/save": None, "/save/a": "latest", "/save/record": "craft", "/save/craft": 2_000_000,
                "/save/first": "1", "/save/second": "2"}
    holds(expected)
    print("ok: stored after space frees, with no further change")

    before = js("writes.started")
    time.sleep(4)
    assert js("writes.started") == before and js("writes.most") == 1
    print("ok: nothing runs while nothing is unsaved")

    page.reload()
    opened()
    assert asked == ["beforeunload"], "Leaving with everything saved must not ask"
    read = js("""["a", "record", "gone", "t29"].map((n) => { const b = fs.read("/save/" + n); return b ? new TextDecoder().decode(b) : null; })""")
    assert read == ["latest", "craft", None, None], read
    assert js("fs.read('/save/craft').length") == 2_000_000
    print("ok: a reload reads it all back")

    break_writes()
    js("""() => text("/save/b", "waiting")""")
    until("the failure to be reported", error)
    assert error() == "The browser stopped the write", error()
    time.sleep(8)  # by now the pause is several seconds
    assert stored() == expected, stored()
    mend_writes()
    started = time.monotonic()
    js("""() => text("/save/c", "new")""")
    until("a new change to retry at once", lambda: error() is None, 3)
    expected |= {"/save/b": "waiting", "/save/c": "new"}
    holds(expected)
    print(f"ok: a new change retries at once ({time.monotonic() - started:.1f} s)")

    # A write refused where it is made, not when the transaction ends.
    js("""() => {
      window.put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function () { throw new DOMException("", "QuotaExceededError"); };
      text("/save/b", "refused");
      fs.remove_file("/save/c");
    }""")
    until("the refused write to be reported", error)
    assert error() == "Storage is full" and stored() == expected, (error(), stored())
    js("() => { IDBObjectStore.prototype.put = window.put; }")
    until("the retry after a refused write", lambda: error() is None, 40)
    expected["/save/b"] = "refused"
    del expected["/save/c"]
    holds(expected)
    print("ok: a refused write is reported and retried")

    break_writes()
    js("""async () => { text("/save/record", "lost"); await turn(); text("/save/a", "lost"); }""")
    until("the failure to be reported", error)
    leave["accept"] = True
    page.reload()
    opened()
    assert asked == ["beforeunload"] * 2, asked
    assert stored() == expected, stored()
    assert js("new TextDecoder().decode(fs.read('/save/record'))") == "craft"
    print("ok: leaving anyway reopens to the last whole state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="chromium", help="Playwright browser channel, such as chrome")
    args = parser.parse_args()
    web = build()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=web))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin = f"http://127.0.0.1:{server.server_port}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page()
        page.add_init_script(COUNT)
        asked, leave, failures = [], {"accept": False}, []

        def dialog(shown):
            asked.append(shown.type)
            shown.accept() if leave["accept"] else shown.dismiss()

        page.on("dialog", dialog)
        page.on("pageerror", lambda e: failures.append(str(e)))
        run(page, page.context.new_cdp_session(page), origin, asked, leave)
        assert not failures, failures
        print(f"Browser storage passed in {args.channel} {browser.version}.")
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
