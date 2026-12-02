"""Check delivered file bytes against MANIFEST.sha256 (before editing the project)."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
failures = []
lines = (root/"MANIFEST.sha256").read_text().splitlines()
for line in lines:
    expected, name = line.split("  ", 1)
    target = (root/name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        failures.append(name)
    elif hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        failures.append(name)
if failures:
    raise SystemExit("Missing or changed files: " + ", ".join(failures))
print(f"Verified {len(lines)} delivered files.")
