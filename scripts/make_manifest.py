"""Build the release checksum manifest from the tracked source/input directories."""
from support import ROOT, digest, save_json

files = []
for directory in ("scripts", "checkpoints", "data", "docs", "figures", "provenance", "study", "third_party", "tools"):
    files.extend(
        p for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "manifest.json"
    )
files.extend((ROOT / directory / "manifest.json") for directory in ("data/ocean/training", "data/ocean/development"))
files.extend(ROOT / name for name in ("README.md", "requirements.txt", "requirements-rollouts.txt", ".gitattributes", ".gitignore") if (ROOT / name).exists())
save_json(ROOT / "provenance/manifest.json", {
    "scope": "public training inputs and registered development evidence",
    "sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)},
})

