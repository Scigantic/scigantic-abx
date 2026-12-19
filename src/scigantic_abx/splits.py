"""Scaffold splits that do not flatter the model.

A random split of a screening library puts near-identical analogues on both sides, so a model
scores well by recognising a series it has already seen. Taylor-Butina clustering on ECFP4 at
Tanimoto >= 0.35 groups those analogues and lets you hold out whole clusters. This is the rule
the OpenADMET / Phare Bio challenge used to build its own train/test split.

A caution learned the expensive way: a cluster-held-out CV can still be optimistic against a
real blind test, and by a lot. On one track a cluster CV tracked the leaderboard to 0.006;
on another, built the same way, it was optimistic by 0.15. Cluster-holdout removes analogue
leakage. It does not make your compound collection resemble someone else's.
"""
from __future__ import annotations

from typing import Sequence

#: The challenge's own clustering parameters.
ECFP4_BITS = 2048
ECFP4_RADIUS = 2
TANIMOTO_CUTOFF = 0.35


def fingerprints(smiles: Sequence[str], *, bits: int = ECFP4_BITS, radius: int = ECFP4_RADIUS):
    """ECFP4 bit vectors, and a mask of which SMILES RDKit could parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    fps, ok = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        ok.append(m is not None)
        if m is not None:
            fps.append(gen.GetFingerprint(m))
    return fps, ok


def butina_clusters(smiles: Sequence[str], *, cutoff: float = TANIMOTO_CUTOFF,
                    bits: int = ECFP4_BITS, radius: int = ECFP4_RADIUS):
    """Taylor-Butina cluster id per input SMILES; -1 where the SMILES did not parse.

    Note the convention mismatch that makes this easy to get wrong: RDKit's Butina takes a
    DISTANCE cutoff, while the literature quotes a SIMILARITY threshold. A Tanimoto
    similarity of 0.35 is a distance of 0.65, and passing 0.35 as the distance silently
    produces far tighter clusters than intended.
    """
    import numpy as np
    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina

    fps, ok = fingerprints(smiles, bits=bits, radius=radius)
    n = len(fps)
    if n == 0:
        return np.full(len(smiles), -1, dtype=int)

    dists: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(dists, n, 1.0 - cutoff, isDistData=True)
    labels = np.full(n, -1, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid

    out = np.full(len(smiles), -1, dtype=int)
    out[np.flatnonzero(ok)] = labels
    return out


def grouped_folds(groups, *, n_folds: int = 5, seed: int = 0):
    """Assign whole clusters to folds, so no cluster spans a split."""
    import numpy as np

    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups[groups >= 0])
    folds = [[] for _ in range(n_folds)]
    for i, c in enumerate(rng.permutation(uniq)):
        folds[i % n_folds].append(c)
    return [np.isin(groups, f) for f in folds]
