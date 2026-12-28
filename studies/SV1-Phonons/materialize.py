"""Reconstruct standalone method folders. Uses the standard library only."""

from pathlib import Path
import argparse, hashlib, json, re, shutil

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def safe(name):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in (".", ".."):
        raise ValueError("Unexpected filename")
    return name


def identity(file):
    if (
        not file.is_file()
        or file.is_symlink()
        or not file.resolve().is_relative_to(ROOT)
    ):
        raise ValueError("Invalid input path")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run(name, out=None):
    index = read(ROOT / "index.json")
    names = list(index["methods"]) if name == "all" else [name]
    for m in names:
        if m not in index["methods"]:
            raise ValueError("Unknown method")
        meta = index["methods"][m]
        location = ROOT / "methods" / safe(m)
        manifest = location / "manifest.json"
        if identity(manifest) != meta["manifest_sha256"]:
            raise ValueError("Changed manifest")
        files = read(manifest)
        target = Path(out) / ("matbench_v0.1_SV1-" + m) if out is not None else None
        if target is not None:
            target.mkdir(parents=True, exist_ok=False)
        for key, digest in files.items():
            path = ROOT / "common" / safe(key)
            if not path.exists():
                path = location / key
            if identity(path) != digest:
                raise ValueError("Unexpected content in " + key)
            if target is not None:
                shutil.copyfile(path, target / key)
        if target is not None:
            shutil.copyfile(manifest, target / manifest.name)
        print(m, len(files) + 1, "files verified", str(target or ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="all")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    run(a.name, a.out)
