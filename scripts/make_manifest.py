#!/usr/bin/env python3
"""Generate `latest.json` update manifest for Jimmy's built-in self-updater."""
import argparse
import datetime
import json
from pathlib import Path
import re

TARGETS = [
    ("x86_64-pc-windows-msvc", ".exe", "Jimmy-Setup-x86_64.exe"),
    ("x86_64-unknown-linux-gnu", "", None),
    ("aarch64-unknown-linux-gnu", "", None),
    ("aarch64-apple-darwin", "", None),
    ("x86_64-apple-darwin", "", None),
]


def read_sha256(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    digest = text.split()[0].lower()
    if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError(f"invalid sha256 in {path}: {text!r}")
    return digest


def workspace_version(root: Path) -> str:
    cargo = (root / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo, re.MULTILINE)
    if not m:
        raise RuntimeError("Could not find workspace version in Cargo.toml")
    return m.group(1)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--version", default=None)
    parser.add_argument("--repo", default="dashw00d/jimmy")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    version = (args.version or workspace_version(root)).lstrip("vV")
    tag = f"v{version}"
    base = f"https://github.com/{args.repo}/releases/download/{tag}"

    targets = {}
    for triple, suffix, installer in TARGETS:
        bin_name = f"jimmy-{triple}{suffix}"
        sha_path = args.dist / f"{bin_name}.sha256"
        if not sha_path.is_file():
            continue
        entry = {
            "url": f"{base}/{bin_name}",
            "sha256": read_sha256(sha_path),
        }
        if installer:
            inst_sha = args.dist / f"{installer}.sha256"
            if inst_sha.is_file():
                entry["installer_url"] = f"{base}/{installer}"
                entry["installer_sha256"] = read_sha256(inst_sha)
        targets[triple] = entry

    if not targets:
        raise SystemExit(f"No packaged target binaries found in {args.dist}")

    manifest = {
        "version": version,
        "tag": tag,
        "published_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "notes_url": f"https://github.com/{args.repo}/releases/tag/{tag}",
        "targets": targets,
    }
    out_path = args.out or (args.dist / "latest.json")
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(targets)} target(s), version {version})")


if __name__ == "__main__":
    main()
