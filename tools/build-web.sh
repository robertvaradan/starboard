#!/usr/bin/env bash
# Builds a starboard game for the browser into one folder to serve: the page,
# starboard-loader.js (web/loader.js), the wasm (gzipped) and its JavaScript
# half, the game's files (gzipped), and build.json, which the loader reads
# on every visit (see web/loader.js). Run it from the game's folder:
#
#   bash <starboard>/tools/build-web.sh --bin my-game [--page web/index.html]
#        [--files assets] [--exclude '*.md'] [--profile release] [--out target/web]
#        [--serve 8000]
#
# --files copies a folder beside the page and lists its files for download
# (repeatable); --exclude keeps matching files there but out of the list.
# Find this script from a game with:
#   cargo metadata --format-version 1 | grep -o '"manifest_path":"[^"]*starboard[^"]*"'
# Needs the wasm32-unknown-unknown target, wasm-bindgen-cli at the version in
# the game's Cargo.lock, gzip and sha256sum.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")/.." && pwd)"
bin= page=web/index.html profile=release out= serve=
dirs=() exclude=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) bin="$2"; shift ;;
    --page) page="$2"; shift ;;
    --files) dirs+=("$2"); shift ;;
    --exclude) exclude+=("$2"); shift ;;
    --profile) profile="$2"; shift ;;
    --release) profile=release ;;
    --out) out="$2"; shift ;;
    --serve) serve="$2"; shift ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
[[ -n "$bin" ]] || { echo "build-web.sh needs --bin" >&2; exit 2; }
target_dir="${CARGO_TARGET_DIR:-$PWD/target}"
out="${out:-$target_dir/web}"
cargo build --profile "$profile" --locked --target wasm32-unknown-unknown --bin "$bin"
rm -rf "$out"
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name "$bin" \
  "$target_dir/wasm32-unknown-unknown/$profile/$bin.wasm"
# The loader imports the JavaScript half from a blob, which can't load files
# beside it.
[[ ! -e "$out/snippets" ]] || { echo "wasm-bindgen wrote snippets/, which the loader can't load" >&2; exit 1; }
cp "$page" "$out/index.html"
cp "$here/web/loader.js" "$out/starboard-loader.js"
for dir in "${dirs[@]}"; do mkdir -p "$out/$(dirname "$dir")"; cp -r "$dir" "$out/$dir"; done

# Everything but the JavaScript is gzipped; the loader unpacks it (a host may
# also send it with its own compression; the loader copes). -n keeps the
# output the same from build to build.
listed=("$out/$bin.js" "$out/${bin}_bg.wasm")
for dir in "${dirs[@]}"; do
  while IFS= read -r -d '' file; do
    name="$(basename "$file")"
    skip=
    for pattern in "${exclude[@]}"; do [[ "$name" == $pattern ]] && skip=1; done
    [[ -n "$skip" ]] || listed+=("$file")
  done < <(find "$out/$dir" -type f -print0 | sort -z)
done
files=()
ids=""
for file in "${listed[@]}"; do
  case "$file" in *.js) ;; *) gzip -9 -n -f "$file"; file="$file.gz" ;; esac
  path="${file#"$out/"}"
  hash=$(sha256sum "$file" | cut -c1-16)
  files+=("[\"$path\", $(wc -c < "$file" | tr -d ' '), \"$hash\"]")
  ids+="$path $hash"$'\n'
done
build=$(printf '%s' "$ids" | sha256sum | cut -c1-16)
list=$(IFS=,; printf '%s' "${files[*]}")
printf '{"build": "%s", "glue": "%s", "wasm": "%s", "files": [%s]}\n' \
  "$build" "$bin.js" "${bin}_bg.wasm.gz" "$list" > "$out/build.json"
printf 'Built %s (build %s)\n' "$out" "$build"
if [[ -n "$serve" ]]; then
  python_command=python
  command -v python >/dev/null || python_command=python3
  printf 'Serving on http://localhost:%s\n' "$serve"
  exec "$python_command" -m http.server "$serve" --bind 127.0.0.1 --directory "$out"
fi
