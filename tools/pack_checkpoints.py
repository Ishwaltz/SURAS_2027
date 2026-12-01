"""Pack only the policy checkpoints used in the paper, after receipt verification."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
import json

from pack_archive import ARMS, LOCK, OUT, SEEDS, STEPS, digest, paths, put_json, read


def pack(root):
    base, uniform, _, _, widths, _, mission, _ = paths(root)
    archives = OUT / "checkpoints"
    archives.mkdir(exist_ok=True)
    inventory = {}
    for arm in [*ARMS, "narrow", "broad"]:
        full = arm in {"narrow", "broad"}
        source = mission / "server" if full else widths if arm.startswith("width") else uniform if arm == "uniform" else base
        runs = source / ("runs" if full else "runs/variance")
        evaluations = source / ("evaluation/variance" if arm in {"rest", "heading", "moving", "route"} else "evaluation")
        with ZipFile(archives / f"{arm}.zip", "w", compression=ZIP_STORED) as bundle:
            for seed, steps in product(SEEDS, STEPS):
                path = runs / f"{arm}-{seed}" / f"policy-{steps}.zip"
                if full and not path.is_file():
                    path = source / "incoming" / path.parent.name / path.name
                member = f"{seed}/policy-{steps}.zip"
                receipt = read(evaluations / f"{arm}-{seed}-{steps}.receipt.json")
                expected_digest = digest(path)
                if full:
                    assert receipt["invocation"]["case_sha256"] == LOCK
                    assert receipt["invocation"]["policy_sha256"] == expected_digest
                else:
                    files = receipt["identity"]["files"]
                    assert files["development-cases.json"] == LOCK and receipt["identity"]["config"]["scope"] == "development"
                    artifacts = {**files, **receipt["identity"].get("new_artifacts", {})}
                    assert [value for name, value in artifacts.items() if ("/" + name).endswith(f"/{arm}-{seed}/policy-{steps}.zip")] == [expected_digest], (arm, seed, steps)
                with ZipFile(path) as policy:
                    card = json.loads(policy.read("data"))
                    assert (card["seed"], card["num_timesteps"], card["_n_updates"]) == (seed, steps, steps-500)
                    assert card.get("tensorboard_log") is None
                bundle.write(path, member)
                inventory[f"{arm}/{member}"] = {"sha256": expected_digest, "updates": steps - 500}
        print(f"{arm}: 60 checkpoints matched to evaluation receipts")
    assert len(inventory) == 600
    put_json(OUT / "provenance/policy-checkpoint-receipts.json", inventory)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    pack(parser.parse_args().archive_root.resolve())


