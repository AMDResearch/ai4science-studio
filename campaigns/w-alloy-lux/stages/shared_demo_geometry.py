"""Build and verify one immutable CAD/DAGMC geometry per campaign and generator key."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shared_geometry(scripts: Path, python: Path, cache: Path,
                    maximum: float = 15.0, minimum: float = 0.2) -> Path:
    if not 0 < minimum <= maximum:
        raise ValueError("mesh sizes must satisfy 0 < minimum <= maximum")
    inputs = {name: digest(scripts / name)
              for name in ("build_demo_sector.py", "demo_sector_geometry.py")}
    request = {"sources": inputs, "python": str(python.resolve()),
               "max_mesh_cm": maximum, "min_mesh_cm": minimum}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            manifest = json.loads((target / "geometry-cache.json").read_text())
            if manifest["request"] != request:
                raise ValueError(f"geometry cache request mismatch: {target}")
            for name in ("dagmc.h5m", "geometry.json"):
                if digest(target / name) != manifest["sha256"][name]:
                    raise ValueError(f"geometry cache hash mismatch: {target / name}")
            return target
        temporary = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=cache))
        try:
            with (temporary / "build.log").open("w") as log:
                subprocess.run([str(python), "-I", str(scripts / "build_demo_sector.py"),
                                "--out", str(temporary), "--max-mesh-cm", str(maximum),
                                "--min-mesh-cm", str(minimum)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            hashes = {}
            for name in ("dagmc.h5m", "geometry.json"):
                path = temporary / name
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"geometry builder did not produce {name}")
                hashes[name] = digest(path)
            json.loads((temporary / "geometry.json").read_text())
            (temporary / "geometry-cache.json").write_text(
                json.dumps({"request": request, "sha256": hashes}, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, target)
        except BaseException:
            if (temporary / "build.log").exists():
                shutil.copy2(temporary / "build.log", cache / f"{key}.failed.log")
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-mesh-cm", type=float, default=15.0)
    parser.add_argument("--min-mesh-cm", type=float, default=0.2)
    args = parser.parse_args()
    print(shared_geometry(args.scripts.resolve(), args.python.resolve(), args.cache.resolve(),
                          args.max_mesh_cm, args.min_mesh_cm))


if __name__ == "__main__":
    main()