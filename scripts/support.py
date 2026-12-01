"""Common readers for the public evidence archive."""
from csv import DictReader, DictWriter
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STEPS = (500000, 1000000)
WIDTHS = {"rest": 28.64788975654116, "width045": 45, "width090": 90, "width135": 135, "uniform": 180}
CASES_SHA256 = "52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_manifest():
    manifest = read(ROOT / "provenance/manifest.json")
    for name, want in manifest["sha256"].items():
        if digest(ROOT / name) != want:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return len(manifest["sha256"])
