"""Licence gating.

The motivating incident: a file distributed under MIT carried eight columns derived from
CO-ADD (University of Queensland), whose terms are "all rights reserved ... Content may not
be reproduced or transmitted without our prior written permission". The file's own licence
field said MIT, so every automated check passed, and a derived table came within one step of
being published. A permissive label on a compilation says nothing about the terms of the
sources inside it.

So loaders here classify every column, and `export_safe` refuses to hand back the encumbered
ones unless the caller states, in the call, that they accept responsibility.
"""
from __future__ import annotations

from dataclasses import dataclass

#: Columns that may not leave the machine, keyed by the prefix that identifies them.
#: Keep this list conservative: a column is encumbered until shown otherwise.
ENCUMBERED_PREFIXES: dict[str, str] = {
    "coadd_os_": (
        "CO-ADD (University of Queensland), all rights reserved. Viewing and local copies "
        "are permitted; reproduction or transmission needs prior written permission. "
        "See https://db.co-add.org/"
    ),
}

#: Sources whose terms permit redistribution with attribution.
REDISTRIBUTABLE: dict[str, str] = {
    "aid_": "PubChem BioAssay, public domain (NCBI).",
    "gadiya_": "Gadiya et al., CC BY 4.0.",
    "zahed_2021_": "Zahed et al. 2021, CC BY 4.0.",
}


@dataclass(frozen=True)
class ColumnLicence:
    column: str
    encumbered: bool
    terms: str


def classify(column: str) -> ColumnLicence:
    """Classify one column. Unknown columns are treated as encumbered, not as free."""
    for prefix, terms in ENCUMBERED_PREFIXES.items():
        if column.startswith(prefix):
            return ColumnLicence(column, True, terms)
    for prefix, terms in REDISTRIBUTABLE.items():
        if column.startswith(prefix):
            return ColumnLicence(column, False, terms)
    return ColumnLicence(
        column,
        True,
        "Unrecognised column: treated as encumbered until its source and terms are known.",
    )


def encumbered_columns(columns) -> list[str]:
    """Which of these columns must not be redistributed."""
    return [c for c in columns if classify(c).encumbered]


def export_safe(df, *, structure_columns=("canonicalized_smiles", "smiles", "SMILES")):
    """Return a copy of `df` with every encumbered column dropped.

    Structure columns pass through: a SMILES string is not itself a CO-ADD measurement.
    Use this before writing any file, figure, table or catalog card.
    """
    keep, dropped = [], []
    for c in df.columns:
        if c in structure_columns or not classify(c).encumbered:
            keep.append(c)
        else:
            dropped.append(c)
    out = df[keep].copy()
    out.attrs["dropped_for_licence"] = dropped
    return out
