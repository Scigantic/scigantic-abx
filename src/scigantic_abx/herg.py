"""hERGCentral: 306,893 compounds of percent inhibition at 10 uM.

The only large public source whose readout matches a percent-inhibition-at-10-uM hERG assay.
Du, Yu, Zou et al., Assay Drug Dev. Technol. 2011, 9(6), 580; IonWorks Quattro population
patch clamp. Distributed through Therapeutics Data Commons from Harvard Dataverse,
doi:10.7910/DVN/7BVDG8.

LICENCE IS CC0 1.0. The Dataverse record declares it outright (rightsIdentifier CC0-1.0);
TDC labels the same data CC BY 4.0 beneath a header reading "Not Specified". The publisher's
own record governs. Cite Du et al. (2011) regardless.

TWO ARTIFACTS, TWO CHECKSUMS. The DOI advertises the md5 of the publisher's ORIGINAL upload
(a CSV, 23,028,836 bytes, c75a5151ba97046b5d7f0ac168338d68) while Dataverse's default download
URL serves a copy it generated on ingest (a TSV, 23,642,622 bytes,
e3bc4610b80a08e1fcb7f0c5471047a6). Verifying the default download against the published
checksum fails and looks exactly like a corrupt transfer. Both carry the same 306,893
compounds and differ only in delimiter and quoting, so `load` sniffs the delimiter rather than
assuming one. Both are mirrored at s3://scigantic-dataverse-7bvdg8.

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

    # Sniff the delimiter: the ingested copy is tab-separated with quoted SMILES, the
    # publisher's original is comma-separated and unquoted. Both are in circulation.
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    sep = "\t" if header.count("\t") >= header.count(",") else ","
    df = pd.read_csv(path, sep=sep)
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
    out.attrs["delimiter"] = sep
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

    # Accept a DataFrame from load() as well as a bare series. to_tiers(df) is the obvious
    # call and used to fail deep inside numpy with "could not convert string to float:
    # 'Cc1occc1...'", because it reached the SMILES column. Resolve it here instead.
    cols = getattr(inhibition, "columns", None)
    if cols is not None:
        # 'herg_at_10um' is what load() emits (already flipped to positive);
        # 'hERG_at_10uM' is the raw file's own column, still on the native negative scale.
        for name in ("herg_at_10um", "hERG_at_10uM"):
            if name in cols:
                conv = getattr(inhibition, "attrs", {}).get("convention", "")
                if name == "hERG_at_10uM" and not conv.startswith("positive"):
                    positive = False
                inhibition = inhibition[name]
                break
        else:
            raise ValueError(
                "to_tiers() got a DataFrame with no inhibition column; expected "
                f"'herg_at_10um' (from herg.load) or 'hERG_at_10uM' (raw file), found "
                f"{list(cols)[:8]}. Pass the percent-inhibition column itself, or a frame "
                "from herg.load()."
            )

    v = np.asarray(inhibition, dtype=float)
    if not positive:
        v = -v
    lo, hi = cuts
    return np.where(v >= hi, 2, np.where(v >= lo, 1, 0)).astype(int)
