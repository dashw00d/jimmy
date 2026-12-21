#!/usr/bin/env python3
"""Package a built release executable with raw self-updater binary, archive, checksums, and CycloneDX SBOM."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import zipfile


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_sha256(path: Path) -> str:
    digest = sha256_file(path)
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def load_sbom(path: Path, include_cactus: bool) -> bytes:
    bom = json.loads(path.read_text(encoding="utf-8"))
    if include_cactus:
        ref = "vendor:cactus@4.1.4"
        bom.setdefault("components", []).append({
            "type": "library",
            "bom-ref": ref,
            "name": "Cactus runtime",
            "version": "4.1.4",
            "licenses": [{"license": {"id": "Apache-2.0"}}],
            "externalReferences": [{
                "type": "distribution",
                "url": "https://huggingface.co/Cactus-Compute/cactus/tree/f4ab2741203a282c6e7b89983de2b5e5b2e805a8/releases/4.1.4",
            }],
        })
        root = bom["metadata"]["component"]["bom-ref"]
        for dep in bom.get("dependencies", []):
            if dep["ref"] == root:
                dep.setdefault("dependsOn", []).append(ref)
                break
    return (json.dumps(bom, indent=2) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("binary", type=Path)
    parser.add_argument("sbom", type=Path)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--with-cactus", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    release = f"jimmy-{args.target}"
    root = Path(__file__).resolve().parents[1]

    # 1. Emit raw target binary + .sha256 for Jimmy's built-in self-updater (`jimmy update`).
    raw_name = release + args.binary.suffix
    raw_path = args.out / raw_name
    shutil.copy2(args.binary, raw_path)
    write_sha256(raw_path)

    # 2. Emit portable archive (.zip on Windows, .tar.gz on Unix) + .sha256 + SBOM.
    files = [(args.binary, args.binary.name), (root / "THIRD_PARTY.md", "THIRD_PARTY.md")]
    cactus_license = root / "licenses/cactus-4.1.4.txt"
    if args.with_cactus and cactus_license.is_file():
        files.append((cactus_license, "licenses/cactus-4.1.4.txt"))
    sbom = load_sbom(args.sbom, include_cactus=args.with_cactus)

    if args.binary.suffix == ".exe":
        path = args.out / (release + ".zip")
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for source, name in files:
                archive.write(source, name)
            archive.writestr("sbom.cdx.json", sbom)
    else:
        path = args.out / (release + ".tar.gz")
        with tarfile.open(path, "w:gz") as archive:
            for source, name in files:
                archive.add(source, arcname=name)
            entry = tarfile.TarInfo("sbom.cdx.json")
            entry.size = len(sbom)
            archive.addfile(entry, io.BytesIO(sbom))

    write_sha256(path)
    (args.out / (release + ".cdx.json")).write_bytes(sbom)


if __name__ == "__main__":
    main()
