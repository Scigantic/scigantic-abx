# scigantic-abx

Antibiotic-relevant chemistry and ADMET data from Python: compound identity across sources,
licence-aware loading, and scaffold splits that do not flatter a model.

## The problem this exists for

Antibacterial activity data is abundant. Human ADMET data is abundant. Their **intersection is
almost empty**, which is the single fact that governs modelling in this space.

Measured against ~789,000 compounds carrying at least one Gram-negative activity value,
matching on InChIKey connectivity blocks:

| ADMET endpoint | public corpus | corpus size | shared compounds |
|---|---|---|---|
| hERG inhibition | hERGCentral | 306,879 | **~271,700 (6.7%)** |
| Plasma protein binding | ChEMBL | 9,676 | ~1,289 (1.0%) |
| HLM intrinsic clearance | ChEMBL | 12,965 | ~407 (0.2%) |
| Caco-2 permeability | ChEMBL | 5,546 | ~394 (0.5%) |
| MDCK-MDR1 permeability | ChEMBL | 3,347 | **~131 (0.3%)** |

hERG is the only endpoint where public data reaches antibiotic chemical space. Everywhere else
there is effectively nothing, which is why transfer learning from public ADMET corpora
measurably *hurts* on those endpoints rather than helping.

Nor does collecting more antibiotics fix it: of 171 marketed ATC-J compounds absent from these
corpora, their 36,815 ChEMBL activity records are MIC, IC50 and Ki values, with roughly **4
protein-binding rows and 13 permeability rows** between them. The data was never measured.

This package cannot close that gap. It handles the parts that go wrong every time instead.

## Install

```bash
pip install scigantic-abx
```

## What it does

### Compound identity across sources

Two corpora rarely agree on a SMILES string for the same compound — they differ on salt form,
protonation and stereochemistry. Matching on the full InChIKey therefore undercounts real
overlap, by enough to change conclusions:

```python
from scigantic_abx import identity

identity.skeleton("CC(N)C(=O)O") == identity.skeleton("C[C@H](N)C(=O)O")   # True
identity.full_key("CC(N)C(=O)O") == identity.full_key("C[C@H](N)C(=O)O")   # False

identity.overlap(left_smiles, right_smiles, processes=4)
# {'shared': 20653, 'left_unparsed': 1, 'rate_of_left': 0.067, ...}
```

Full-key matching found 18,939 shared compounds where connectivity matching found 20,653 — and
63 versus 98 on a smaller join. `overlap` always reports how many rows it could not key,
because an overlap of zero means something different when half the input failed to parse.

### hERG, with the sign convention fixed

hERGCentral encodes inhibition **negative**: a compound at −64.7 is a strong blocker, and the
dataset's own flag is exactly `hERG_at_10uM < -50`. Most other sources — including the
OpenADMET / Phare Bio challenge — report percent inhibition as a positive number. Joining them
without flipping the sign turns every blocker into an apparent enhancer.

```python
from scigantic_abx import herg

df = herg.load("herg_central.tab")        # positive convention, blockers read high
df.attrs["convention"]                     # 'positive = block'
herg.load("herg_central.tab", raw=True)    # the file exactly as shipped

herg.to_tiers(df.herg_at_10um)             # 0 / 1 / 2 at the 30% and 70% cut points
```

`load` verifies the shipped `hERG_inhib` flag against the documented convention and raises if
they disagree, rather than silently returning sign-flipped data.

### Licence gating

A compilation's own licence says nothing about the terms of the sources inside it. One widely
used Gram-negative compendium is labelled MIT and carries eight columns derived from CO-ADD
(University of Queensland), **all rights reserved** — viewing and local copies permitted,
reproduction and transmission not. Every automated licence check passes; a derived table is one
step from being published.

```python
from scigantic_abx import antibacterial, licence

antibacterial.describe("public_gram_negative_wide_df.csv.gz")["encumbered_columns"]
# ['coadd_os_Acinetobacter baumannii_ATCC 19606_32_ug/mL', ...]

df = antibacterial.load_gram_negative(path)                         # CO-ADD columns excluded
df = antibacterial.load_gram_negative(path, include_encumbered=True) # local analysis only

licence.export_safe(df)   # call before writing ANY file, figure, table or data card
```

Unrecognised columns are treated as encumbered, not as free.

### Censoring and units

A value reported at `> 32 ug/mL` was inactive at the highest dose tested; the 32 is the edge of
the experiment, not a measurement. Loading it as a float converts a censoring boundary into
data. Loaders keep value and modifier columns together, and `unit_of` reports a column's
screening concentration rather than guessing:

```python
antibacterial.unit_of("coadd_os_Escherichia coli_ATCC 25922_32_ug/mL")
# {'concentration': 32.0, 'unit': 'ug/mL'}
antibacterial.unit_of("gadiya_pmic_gram_negative__pMIC")
# {'concentration': None, 'unit': 'pMIC', 'note': 'negative log10 of molar MIC'}
```

### Scaffold splits

Taylor–Butina clustering on ECFP4 at Tanimoto ≥ 0.35 — the rule the OpenADMET / Phare Bio
challenge used for its own train/test split:

```python
from scigantic_abx import splits

groups = splits.butina_clusters(smiles)        # -1 where the SMILES did not parse
folds = splits.grouped_folds(groups, n_folds=5)
```

RDKit's Butina takes a *distance* cutoff while the literature quotes a *similarity* threshold;
passing 0.35 as a distance silently produces far tighter clusters than intended. This wraps it
so the published number is what you pass.

**A caution.** Cluster holdout removes analogue leakage. It does not make your compound
collection resemble anyone else's. On one blind-challenge track a cluster CV tracked the
leaderboard to 0.006; on another, built identically, it was optimistic by 0.15.

## Data sources

| Source | Terms | Notes |
|---|---|---|
| hERGCentral (Du et al. 2011) | CC0 1.0 or CC BY 4.0 — ambiguous | Dataverse `10.7910/DVN/7BVDG8` says CC0; TDC says CC BY 4.0 under a "Not Specified" header. Cite Du et al. and TDC to satisfy either. |
| PubChem BioAssay | Public domain | AIDs 710, 1053175 |
| Gadiya et al. | CC BY 4.0 | |
| Zahed et al. 2021 | CC BY 4.0 | |
| CO-ADD | **All rights reserved** | Local use only. Never redistributed by this package. |

This package ships no data. It reads files you already hold.

## Licence

MIT
