#!/bin/sh -ex

# Needs: rustup target wasm32-unknown-unknown, wasm-pack.
# See .github/workflows/build_wasm.yml for the CI environment setup.
cd "$(dirname "$0")/.."

# The wasm-bindgen CLI must be exactly the wasm-bindgen crate version in Cargo.lock, otherwise
# the generated glue fails with a schema version mismatch.
WB_VERSION=$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/[^0-9.]/, ""); print; exit }' Cargo.lock)
[ -n "$WB_VERSION" ]
CLI_VERSION=$(wasm-bindgen --version 2>/dev/null | awk '{ print $2 }') || true
if [ "$CLI_VERSION" != "$WB_VERSION" ]; then
  cargo install wasm-bindgen-cli --version "$WB_VERSION" --locked --force
fi
test "$(wasm-bindgen --version | awk '{ print $2 }')" = "$WB_VERSION"

cd ./libDF/
wasm-pack build --target no-modules --features wasm
