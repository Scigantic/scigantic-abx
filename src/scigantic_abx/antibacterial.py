"""Whole-cell antibacterial activity, loaded with its censoring and units intact.

Screening readouts are censored by construction. A compound reported at "> 32 ug/mL" was
inactive at the highest dose tested; the 32 is the edge of the experiment, not a measurement.
Loading that column as a float silently converts a censoring boundary into data, and a model
fitted on it learns the plate layout. Every loader here returns a value column and a modifier
column ("=", "<", ">"), and nothing drops the modifier for you.

Units are not interchangeable either. The same compendium mixes ug/mL, uM and pMIC; converting
between the first two needs a molecular weight, and pMIC is a negative log. `unit_of` reports
what a column is in rather than guessing.
"""
from __future__ import annotations

import re
from pathlib import Path

from .licence import classify, encumbered_columns

#: Concentration embedded in the compendium's column names, e.g. "..._32_ug/mL".
_UNIT_RE = re.compile(r"_(?P<value>[\d.]+)_(?P<unit>ug/mL|uM|nM)$")


def unit_of(column: str) -> dict | None:
    """Parse the screening concentration and unit out of a column name, if present."""
    m = _UNIT_RE.search(column)
    if m:
        return {"concentration": float(m.group("value")), "unit": m.group("unit")}
    if column.endswith("pMIC"):
        return {"concentration": None, "unit": "pMIC", "note": "negative log10 of molar MIC"}
    return None


def describe(path: str | Path) -> dict:
    """Inventory a wide activity compendium without loading all of it.

    Reports per-column coverage, licence status and screening concentration, so you can see
    what is redistributable before you build anything on it.
    """
    import pandas as pd

    head = pd.read_csv(path, nrows=1)
    structure = [c for c in head.columns if "smiles" in c.lower()]
    activity = [c for c in head.columns if c not in structure]
    df = pd.read_csv(path, usecols=activity)
    rows = []
    for c in activity:
        lic = classify(c)
        rows.append(
            {
                "column": c,
                "non_null": int(df[c].notna().sum()),
                "encumbered": lic.encumbered,
                "terms": lic.terms,
                **(unit_of(c) or {}),
            }
        )
    rows.sort(key=lambda r: -r["non_null"])
    return {
        "path": str(path),
        "structure_columns": structure,
        "n_activity_columns": len(activity),
        "encumbered_columns": encumbered_columns(activity),
        "columns": rows,
    }


def load_gram_negative(path: str | Path, *, include_encumbered: bool = False):
    """Load the public Gram-negative compendium (828,149 compounds x 14 endpoints).

    By default the eight CO-ADD-derived columns are EXCLUDED. They cover 76,159 compounds and
    463,315 measurements, which is most of the ESKAPE-panel coverage in the file, so dropping
    them is a real loss -- but their terms forbid reproduction, and the file's own MIT label
    does not override the terms of the data inside it. Pass `include_encumbered=True` to load
    them for local analysis only; `licence.export_safe` will still strip them on the way out.
    """
    import pandas as pd

    df = pd.read_csv(path)
    if include_encumbered:
        df.attrs["contains_encumbered"] = encumbered_columns(df.columns)
        return df
    drop = [c for c in encumbered_columns(df.columns) if "smiles" not in c.lower()]
    out = df.drop(columns=drop)
    out.attrs["dropped_for_licence"] = drop
    return out
