"""Compound identity across sources that canonicalise differently.

Two sources rarely agree on a SMILES string for the same compound: they differ on salt form,
protonation and stereo. Matching on the full InChIKey therefore UNDERCOUNTS real overlap, and
the undercount is large enough to change conclusions. Measured on real joins:

    ChEMBL PPB   x gram-negative actives:     63 full-key ->     98 connectivity  (+56%)
    hERGCentral  x gram-negative actives: 18,939 full-key -> 20,653 connectivity   (+9%)

The InChIKey's first block is the connectivity layer: same skeleton, any salt, charge or
stereo. That is the right unit for "is this the same compound" when joining assay corpora.
Use `full_key` when stereochemistry is the point (an enantiomer with a different activity).
"""
from __future__ import annotations

from typing import Iterable, Sequence

_BLOCK = 14  # length of the InChIKey connectivity block


def _mol(smiles: str):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None


def skeleton(smiles: str) -> str | None:
    """InChIKey connectivity block, or None if RDKit rejects the SMILES.

    None is returned rather than raised: assay corpora contain unparseable rows, and a join
    that dies on row 400,000 is less useful than one that reports how many it could not key.
    """
    m = _mol(smiles)
    if m is None:
        return None
    from rdkit import Chem

    try:
        key = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return key[:_BLOCK] if key else None


def full_key(smiles: str) -> str | None:
    """Complete InChIKey, including stereo and protonation layers."""
    m = _mol(smiles)
    if m is None:
        return None
    from rdkit import Chem

    try:
        return Chem.MolToInchiKey(m) or None
    except Exception:
        return None


def keys(smiles: Sequence[str], *, how: str = "skeleton", processes: int = 1) -> list[str | None]:
    """Key a list of SMILES. `how` is "skeleton" or "full".

    Keying 300k molecules is minutes of CPU, so `processes > 1` forks a pool. RDKit objects
    do not cross process boundaries, which is why the workers take SMILES strings and return
    strings rather than molecules.
    """
    fn = skeleton if how == "skeleton" else full_key
    if processes <= 1:
        return [fn(s) for s in smiles]
    from multiprocessing import Pool

    with Pool(processes) as pool:
        return pool.map(fn, list(smiles), chunksize=500)


def overlap(left: Iterable[str], right: Iterable[str], *, how: str = "skeleton",
            processes: int = 1) -> dict:
    """How many compounds two SMILES collections share.

    Returns the counts AND the number each side could not key, because an overlap of zero
    means something different when half the input failed to parse.
    """
    lk = keys(list(left), how=how, processes=processes)
    rk = keys(list(right), how=how, processes=processes)
    lset = {k for k in lk if k}
    rset = {k for k in rk if k}
    shared = lset & rset
    return {
        "how": how,
        "left_n": len(lk),
        "right_n": len(rk),
        "left_keyed": len(lset),
        "right_keyed": len(rset),
        "left_unparsed": sum(k is None for k in lk),
        "right_unparsed": sum(k is None for k in rk),
        "shared": len(shared),
        "rate_of_left": len(shared) / len(lset) if lset else 0.0,
        "rate_of_right": len(shared) / len(rset) if rset else 0.0,
    }
