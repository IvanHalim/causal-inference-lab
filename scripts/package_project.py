"""Build the project ZIP from the reviewed, checksummed release inventory."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "causal-inference-lab/"


def package(out):
    manifest = ROOT/"MANIFEST.sha256"
    sources = {"MANIFEST.sha256": manifest.read_bytes()}
    for line in sources["MANIFEST.sha256"].decode().splitlines():
        expected, name = line.split("  ", 1)
        rel = Path(name)
        path = ROOT/rel
        if rel.is_absolute() or ".." in rel.parts or not path.resolve().is_relative_to(ROOT) or name in sources:
            raise ValueError(f"Invalid manifest entry {name!r}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"File differs from release manifest: {name}")
        sources[name] = data
    if out.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip output file.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        staged = Path(directory)/"project.zip"
        with ZipFile(staged, "w") as archive:
            for name, data in sorted(sources.items()):
                record = ZipInfo(PREFIX+name, date_time=(1980, 1, 1, 0, 0, 0))
                record.create_system = 3
                record.external_attr = 0o100644 << 16
                archive.writestr(record, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(staged) as archive:
            if archive.testzip() or len(archive.namelist()) != len(sources):
                raise ValueError("Archive verification failed.")
        staged.replace(out)
    print(f"{out}  {len(sources)} files  {out.stat().st_size} bytes")
    print(f"SHA-256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/causal-inference-lab-1.1.0.zip")
    package(parser.parse_args().out)
