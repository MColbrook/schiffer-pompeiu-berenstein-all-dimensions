"""Check the distributed files with the standard library. No proof code is run."""

from hashlib import sha256
from pathlib import Path, PurePosixPath

root = Path(__file__).resolve().parent
manifest = root / "SHA256SUMS.txt"
seen = set()
errors = []
for line in manifest.read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or name in seen or ":" in name or "\\" in name:
        raise SystemExit("Invalid manifest entry: " + name)
    seen.add(name)
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        errors.append("Missing or outside package: " + name)
    elif sha256(path.read_bytes()).hexdigest() != expected:
        errors.append("Changed: " + name)
if errors or not seen:
    raise SystemExit("\n".join(errors) or "Empty manifest")
print(f"Matched all {len(seen)} file digests. No numerical checks were run.")
