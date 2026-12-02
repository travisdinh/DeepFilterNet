#!/usr/bin/env python3
"""Print the workspace MSRV: the highest `rust-version` among the *direct* dependencies of the
workspace members (the definition in specs/001-toolchain-modernization). The transitive maximum
is printed to stderr for information only: cargo does not enforce a dependency's declared
`rust-version` at build time, so the exact-toolchain build (TC-010) is the real check.

Usage: compute_msrv.py [--top N]   (run from the repository root; needs `cargo metadata`)
"""

import argparse
import json
import subprocess
import sys


def version_key(v: str) -> tuple:
    return tuple(int(p) for p in v.split("."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--top", type=int, default=0, help="also list the N packages with the highest rust-version"
    )
    args = ap.parse_args()
    meta = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--locked"])
    )
    by_id = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    members = set(meta["workspace_members"])
    direct = {d["pkg"] for m in members for d in nodes[m]["deps"]} - members

    def with_msrv(ids):
        pkgs = [by_id[i] for i in ids if by_id[i].get("rust_version")]
        return sorted(pkgs, key=lambda p: version_key(p["rust_version"]), reverse=True)

    pkgs = with_msrv(direct)
    if args.top:
        for p in pkgs[: args.top]:
            print(f"{p['rust_version']:>8}  {p['name']} {p['version']}")
    transitive = with_msrv(set(nodes) - members)
    if transitive and (not pkgs or transitive[0]["rust_version"] != pkgs[0]["rust_version"]):
        t = transitive[0]
        print(
            f"note: transitive max is {t['rust_version']} ({t['name']} {t['version']})",
            file=sys.stderr,
        )
    print(pkgs[0]["rust_version"] if pkgs else "unknown")


if __name__ == "__main__":
    main()
