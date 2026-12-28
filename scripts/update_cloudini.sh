#!/usr/bin/env bash
# Replaces the C++ codec that pureini builds with the one of an upstream Cloudini release.
# Usage: scripts/update_cloudini.sh 1.6.0
set -euo pipefail

version="${1:?usage: scripts/update_cloudini.sh <cloudini version>}"
vendor="$(cd "$(dirname "$0")/.." && pwd)/pureini/rust/vendor"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mkdir "$work/upstream"
curl -sSfL "https://github.com/facontidavide/cloudini/archive/refs/tags/${version}.tar.gz" |
  tar -xz -C "$work/upstream" --strip-components=1
library="$work/upstream/cloudini_lib"

# The version and checksum that this release was tested with
find_sse2neon="$library/cmake/find_or_download_sse2neon.cmake"
sse2neon_version="$(sed -n 's/^ *set(version \([0-9.]*\))$/\1/p' "$find_sse2neon")"
sse2neon_sha256="$(sed -n 's/^ *set(sha256 \([0-9a-f]*\))$/\1/p' "$find_sse2neon")"
curl -sSfL "https://raw.githubusercontent.com/DLTcollab/sse2neon/v${sse2neon_version}/sse2neon.h" \
  -o "$work/sse2neon.h"
actual="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' \
  "$work/sse2neon.h")"
if [[ -z "$sse2neon_sha256" || "$actual" != "$sse2neon_sha256" ]]; then
  echo "sse2neon ${sse2neon_version} does not match the checksum in ${find_sse2neon##*/}" >&2
  exit 1
fi

rm -rf "$vendor"
mkdir -p "$vendor/cloudini" "$vendor/sse2neon"
cp -R "$library/src" "$library/include" "$work/upstream/LICENSE" "$vendor/cloudini"
# Not needed here: ROS messages and the WebAssembly interface
rm "$vendor"/cloudini/src/{ros_msg_utils,wasm_functions}.cpp
echo "$version" >"$vendor/cloudini/VERSION"
cp "$work/sse2neon.h" "$vendor/sse2neon"

echo "Vendored Cloudini ${version} and sse2neon ${sse2neon_version}. Now run the pureini tests."
