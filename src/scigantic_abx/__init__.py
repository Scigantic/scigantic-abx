"""Antibiotic-relevant chemistry and ADMET data from Python.

Antibacterial activity data is abundant and human ADMET data is abundant; their INTERSECTION
is almost empty. Measured against ~789,000 compounds with Gram-negative activity:

    hERG (hERGCentral, n=306,879)      ~271,700 shared   6.7%
    plasma protein binding (ChEMBL)        ~1,289        1.0%
    HLM intrinsic clearance (ChEMBL)         ~407        0.2%
    Caco-2 permeability (ChEMBL)             ~394        0.5%
    MDCK-MDR1 permeability (ChEMBL)          ~131        0.3%

hERG is the only endpoint where public data reaches antibiotic chemical space. That is why
transfer learning from public ADMET corpora measurably HURTS on the other endpoints, and why
"scrape more antibiotics" does not help: of 171 marketed ATC-J compounds, their 36,815 ChEMBL
records are MIC/IC50/Ki with roughly 4 protein-binding and 13 permeability rows between them.

This package does not fix that gap -- no package can. It handles the parts that are
error-prone every time someone works in this space: matching compounds across sources that
canonicalise differently, keeping censoring and units attached to screening readouts,
tracking which columns may legally leave the machine, and splitting by scaffold cluster.
"""
from . import antibacterial, herg, identity, licence, splits
from .identity import full_key, overlap, skeleton
from .licence import encumbered_columns, export_safe
from .splits import butina_clusters, grouped_folds

__version__ = "0.1.0"
__all__ = [
    "antibacterial",
    "herg",
    "identity",
    "licence",
    "splits",
    "skeleton",
    "full_key",
    "overlap",
    "export_safe",
    "encumbered_columns",
    "butina_clusters",
    "grouped_folds",
]
