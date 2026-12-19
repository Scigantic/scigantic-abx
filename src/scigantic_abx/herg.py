"""hERGCentral: 306,893 compounds of percent inhibition at 10 uM.

The only large public source whose readout matches a percent-inhibition-at-10-uM hERG assay.
Du, Yu, Zou et al., Assay Drug Dev. Technol. 2011, 9(6), 580; IonWorks Quattro population
patch clamp. Distributed through Therapeutics Data Commons from Harvard Dataverse,
doi:10.7910/DVN/7BVDG8.

LICENCE IS AMBIGUOUS. The Dataverse record states CC0 1.0; TDC states CC BY 4.0 beneath a
header reading "Not Specified". Both are permissive, so use is safe either way, but cite
Du et al. (2011) and TDC to satisfy the stricter reading.

THE SIGN CONVENTION IS THE TRAP, and it is silent. In the distributed file, inhibition is
encoded NEGATIVE: a compound at -64.7 is a strong blocker, and the dataset's own
`hERG_inhib` flag is exactly `hERG_at_10uM < -50`. Verified on the full file:

    hERG_inhib == 1 (n= 13,744): median -64.74, 100.0% below -50
    hERG_inhib == 0 (n=293,149): median   2.45,   0.0% below -50

Most other sources, including the OpenADMET/Phare Bio challenge, report percent inhibition
as a POSITIVE number (median 17%, a high-potency tier at >= 70%). Joining the two without
flipping the sign silently turns every blocker into an apparent enhancer. `load()` returns
the positive convention by default for that reason; pass `raw=True` for the file as shipped.
"""
from __future__ import annotations

from pathlib import Path

#: Threshold on the NATIVE (negative) scale that reproduces the dataset's own blocker flag.
NATIVE_BLOCKER_THRESHOLD = -50.0


def load(path: str | Path, *, raw: bool = False, dropna: bool = True):
    """Load hERGCentral from the TDC tab-separated export.

    Returns columns: smiles, herg_at_1um, herg_at_10um, is_blocker.
    By default inhibition is returned POSITIVE (higher = more block). With `raw=True` the
    file's native negative convention is preserved and no sign is touched.
    """
    import pandas as pd

    df = pd.read_csv(path, sep="\t")
    missing = {"X", "hERG_at_1uM", "hERG_at_10uM"} - set(df.columns)
    if missing:
        raise ValueError(f"not a hERGCentral export; missing columns {sorted(missing)}")

    out = pd.DataFrame(
        {
            "smiles": df["X"].astype(str).str.strip('"'),
            "herg_at_1um": df["hERG_at_1uM"].astype(float),
            "herg_at_10um": df["hERG_at_10uM"].astype(float),
        }
    )
    # Derive the flag from the native scale BEFORE any sign change, so the definition is
    # anchored to the convention the file actually uses.
    out["is_blocker"] = out["herg_at_10um"] < NATIVE_BLOCKER_THRESHOLD
    if "hERG_inhib" in df.columns:
        shipped = df["hERG_inhib"].astype(int).to_numpy().astype(bool)
        if not (shipped == out["is_blocker"].to_numpy()).all():
            n = int((shipped != out["is_blocker"].to_numpy()).sum())
            raise ValueError(
                f"{n} rows disagree with the shipped hERG_inhib flag: the sign convention "
                "of this file is not the one documented here. Inspect before using it."
            )
    if not raw:
        out["herg_at_1um"] = -out["herg_at_1um"]
        out["herg_at_10um"] = -out["herg_at_10um"]
    if dropna:
        out = out.dropna(subset=["herg_at_10um"])
    out.attrs["convention"] = "native (negative = block)" if raw else "positive = block"
    out.attrs["citation"] = (
        "Du F, Yu H, Zou B, et al. hERGCentral. Assay Drug Dev Technol. 2011;9(6):580-588. "
        "Distributed via Therapeutics Data Commons, Harvard Dataverse doi:10.7910/DVN/7BVDG8."
    )
    return out


def to_tiers(inhibition, *, cuts=(30.0, 70.0), positive: bool = True):
    """Discretise percent inhibition into low/medium/high tiers (0/1/2).

    `cuts` are on the POSITIVE convention. With `positive=False` the input is taken to be the
    native negative scale and is flipped before comparison, so the same cuts apply.

    Tier boundaries sit inside assay noise: hERG replicate agreement is about 5.5 percentage
    points, so a compound measured at 28 and one at 32 differ by less than the measurement
    error yet land in different tiers. Treat tier labels near a cut as unreliable.
    """
    import numpy as np

    v = np.asarray(inhibition, dtype=float)
    if not positive:
        v = -v
    lo, hi = cuts
    return np.where(v >= hi, 2, np.where(v >= lo, 1, 0)).astype(int)
