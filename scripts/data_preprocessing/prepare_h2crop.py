"""Verify the H2Crop download, extract the HDF5 windows and build the segment cache.

Download the files listed in data_access/public_data_sources.md first. AGRIHSI_H2CROP is the folder that holds them;
SEVEN_ZIP is the 7-Zip executable when it is not on the PATH.
"""

import hashlib
import json
import subprocess

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.cache import build_cache  # noqa: E402
from agrihsi.splits import design_summary, load_split_list  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def main() -> None:
    config = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    for name, key in (("h5_data.7z", "h5_sha256"), ("label_parcels.7z", "label_parcels_sha256"),
                      ("prior_parcels.7z", "prior_parcels_sha256")):
        path = DATA / name
        if not path.is_file():
            if name == "h5_data.7z":
                raise SystemExit(f"{path} is missing")
            continue
        found = sha256(path)
        if found != config[key]:
            raise SystemExit(f"{name}: SHA-256 {found} differs from the published value")
        print(f"{name}: checksum matched", flush=True)
    rows = []
    for split in ("train", "val", "test"):
        rows.extend(load_split_list(DATA / "data_list" / f"{split}.txt", split))
    destination = ROOT / "outputs" / "design_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(jsonable(design_summary(rows)), indent=2), encoding="utf-8")
    h5_root = DATA / "h5"
    if len(list(h5_root.rglob("*.h5"))) < int(config["expected_h5_files"]):
        subprocess.run([os.environ.get("SEVEN_ZIP", "7z"), "x", str(DATA / "h5_data.7z"), f"-o{h5_root}", "-y"],
                       check=True)
    summary = build_cache(h5_root, rows, DATA / "cache" / "parcels.npz")
    print(f"segments {summary['n_segments']}", flush=True)


if __name__ == "__main__":
    main()
