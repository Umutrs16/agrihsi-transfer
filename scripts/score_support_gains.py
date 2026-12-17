"""Rescore stored predictions on the label sets already defined for evaluation.

No model is refitted. Each conditional gain is the paired difference between
T+H and T+M on the same segments, seeds and tile draws.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agrihsi.density_audit import SEEDS, TileDraws, summarize  # noqa: E402
from agrihsi.sampling import INPUTS  # noqa: E402
from score_density_audit import col  # noqa: E402

AUDIT = ROOT / "outputs" / "temporal_density" / "audit"
R4 = ROOT / "outputs" / "temporal_density" / "r4"
PROTOCOLS = ("T1", "T3", "T4d", "T4g")
PERIODS = ("annual", "enmap")


def labels_of(frame: pd.DataFrame, tier: str) -> np.ndarray:
    text = frame.loc[frame.tier == tier, "labels"].iloc[0]
    return np.array([int(part) for part in str(text).split()], dtype=int)


def main() -> None:
    sets = pd.read_csv(R4 / "evaluation_sets.csv")
    influence = pd.read_csv(R4 / "sampling_influence.csv")
    omitted = influence[(influence.scope == "omit3") & (influence.model == "Transformer")
                        & (influence.cutoff == "annual") & (influence.tier == "primary")]
    if len(omitted) != 1 or int(omitted.tiles.iloc[0]) != 17:
        raise SystemExit(f"group-3 omission does not resample 17 tiles: {omitted.to_dict('records')}")
    names = ["segment_id", "tile_id", "level2"]
    needed = [col("Transformer", cut, protocol, rep, seed)
              for cut in PERIODS for protocol in PROTOCOLS for rep in INPUTS for seed in SEEDS]
    panel = pd.read_parquet(R4 / "oof_panel.parquet", columns=names + needed)
    truth = panel.level2.to_numpy()
    rows = []
    for tier in ("primary", "archive", "outer", "common", "crops"):
        labels = labels_of(sets, tier)
        draw = TileDraws(truth, panel.tile_id.to_numpy(), labels, n_boot=2000, seed=20261210)
        if draw.n_tiles != 31:
            raise SystemExit(f"{tier} does not use the 31 located tiles")
        for cut in PERIODS:
            for protocol in PROTOCOLS:
                scored = {rep: np.stack([draw.score(panel[col("Transformer", cut, protocol, rep, seed)].to_numpy())
                                         for seed in SEEDS]) for rep in INPUTS}
                conditional = summarize(scored["TH"] - scored["TM"])
                rows.append(dict(
                    tier=tier, cutoff=cut, protocol=protocol, n=int((np.isin(truth, labels)).sum()),
                    tiles=draw.n_tiles, k=len(labels),
                    T=float(scored["T"][:, 0].mean()), TM=float(scored["TM"][:, 0].mean()),
                    TH=float(scored["TH"][:, 0].mean()), **conditional))
    out = pd.DataFrame(rows)
    dest = R4 / "recomputed"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "support_gains.csv", index=False)
    published = R4 / "support_gains.csv"
    if published.is_file():
        pd.testing.assert_frame_equal(pd.read_csv(dest / "support_gains.csv"), pd.read_csv(published),
                                      rtol=0, atol=1e-12)
        print(f"Matched {len(out)} published label-set gains.")
    else:
        out.to_csv(published, index=False)
        print(f"Wrote {len(out)} label-set gains.")


if __name__ == "__main__":
    main()
