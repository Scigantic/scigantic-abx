"""Tests for the behaviours that are easy to get wrong, not for pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scigantic_abx import herg, identity, licence, splits
from scigantic_abx.antibacterial import unit_of


# --- licence gating -------------------------------------------------------------------
def test_coadd_columns_are_encumbered():
    c = licence.classify("coadd_os_Escherichia coli_ATCC 25922_32_ug/mL")
    assert c.encumbered
    assert "CO-ADD" in c.terms


def test_unknown_columns_default_to_encumbered():
    # A column we cannot attribute must not be assumed free.
    assert licence.classify("mystery_assay_2027").encumbered


def test_public_columns_are_redistributable():
    assert not licence.classify("aid_0000710_e_coli_BW25113_100_uM").encumbered
    assert not licence.classify("zahed_2021_e_coli_BW25113_deltaTolC_10_uM").encumbered


def test_export_safe_drops_encumbered_but_keeps_structures():
    df = pd.DataFrame(
        {
            "canonicalized_smiles": ["CCO"],
            "aid_0000710_e_coli_BW25113_100_uM": [1.0],
            "coadd_os_Escherichia coli_ATCC 25922_32_ug/mL": [0.0],
        }
    )
    out = licence.export_safe(df)
    assert "canonicalized_smiles" in out.columns
    assert "aid_0000710_e_coli_BW25113_100_uM" in out.columns
    assert not any(c.startswith("coadd_os_") for c in out.columns)
    assert out.attrs["dropped_for_licence"] == [
        "coadd_os_Escherichia coli_ATCC 25922_32_ug/mL"
    ]


# --- identity -------------------------------------------------------------------------
def test_skeleton_ignores_salt_and_stereo():
    # Same skeleton, different stereo and salt form: one connectivity block, two full keys.
    plain = identity.skeleton("CC(N)C(=O)O")
    stereo = identity.skeleton("C[C@H](N)C(=O)O")
    assert plain is not None and plain == stereo
    assert identity.full_key("CC(N)C(=O)O") != identity.full_key("C[C@H](N)C(=O)O")


def test_skeleton_returns_none_for_garbage_rather_than_raising():
    assert identity.skeleton("not a molecule at all") is None
    assert identity.skeleton(None) is None


def test_overlap_reports_unparsed_counts():
    r = identity.overlap(["CCO", "bogus{{"], ["CCO"])
    assert r["shared"] == 1
    assert r["left_unparsed"] == 1


# --- hERG sign convention ---------------------------------------------------------------
def test_load_flips_sign_to_positive_and_preserves_blocker_flag(tmp_path):
    # Native file: blockers are NEGATIVE and hERG_inhib == (value < -50).
    f = tmp_path / "herg.tab"
    f.write_text(
        "ID\tX\thERG_at_1uM\thERG_at_10uM\thERG_inhib\n"
        "1\t\"CCO\"\t5.0\t2.45\t0\n"
        "2\t\"CCN\"\t-20.0\t-64.74\t1\n"
    )
    out = herg.load(f)
    assert out.attrs["convention"] == "positive = block"
    # The blocker now reads as a positive percentage.
    assert out.loc[out.smiles == "CCN", "herg_at_10um"].iloc[0] == pytest.approx(64.74)
    assert out.loc[out.smiles == "CCO", "herg_at_10um"].iloc[0] == pytest.approx(-2.45)
    assert out.loc[out.smiles == "CCN", "is_blocker"].iloc[0]
    assert not out.loc[out.smiles == "CCO", "is_blocker"].iloc[0]
    # raw=True leaves the file's own convention alone.
    assert herg.load(f, raw=True).loc[1, "herg_at_10um"] == pytest.approx(-64.74)


def test_load_rejects_a_file_whose_sign_convention_disagrees(tmp_path):
    # If hERG_inhib does not match value < -50, the documented convention does not hold.
    f = tmp_path / "bad.tab"
    f.write_text(
        "ID\tX\thERG_at_1uM\thERG_at_10uM\thERG_inhib\n"
        "1\t\"CCO\"\t5.0\t64.74\t1\n"  # positive value flagged as a blocker
    )
    with pytest.raises(ValueError, match="sign convention"):
        herg.load(f)


def test_tiers_use_the_challenge_cut_points():
    assert list(herg.to_tiers([10.0, 50.0, 85.0])) == [0, 1, 2]
    # Exactly on a cut goes to the higher tier, matching a ">= 30%" / ">= 70%" reading.
    assert list(herg.to_tiers([30.0, 70.0])) == [1, 2]
    # Native negative input with positive=False gives the same answer.
    assert list(herg.to_tiers([-85.0], positive=False)) == [2]


# --- units and censoring ------------------------------------------------------------------
def test_unit_of_parses_screening_concentration():
    assert unit_of("coadd_os_Escherichia coli_ATCC 25922_32_ug/mL") == {
        "concentration": 32.0,
        "unit": "ug/mL",
    }
    assert unit_of("zahed_2021_e_coli_BW25113_deltaTolC_10_uM")["unit"] == "uM"
    assert unit_of("gadiya_pmic_gram_negative__pMIC")["unit"] == "pMIC"
    assert unit_of("canonicalized_smiles") is None


# --- splits ---------------------------------------------------------------------------
def test_butina_uses_similarity_not_distance_for_the_cutoff():
    # Two close analogues and one unrelated molecule. At similarity 0.35 the analogues
    # cluster together; if the cutoff were passed through as a DISTANCE they would not.
    smis = ["c1ccccc1CCN", "c1ccccc1CCNC", "C1CC1OP(=O)(O)O"]
    lab = splits.butina_clusters(smis)
    assert lab[0] == lab[1]
    assert lab[2] != lab[0]


def test_unparsed_smiles_get_cluster_minus_one():
    lab = splits.butina_clusters(["CCO", "garbage{{{"])
    assert lab[1] == -1


def test_grouped_folds_never_split_a_cluster():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    masks = splits.grouped_folds(groups, n_folds=5, seed=0)
    assert sum(m.sum() for m in masks) == len(groups)
    for m in masks:
        for c in np.unique(groups[m]):
            # Every member of a cluster lands in the same fold.
            assert m[groups == c].all()


def test_load_sniffs_comma_separated_original(tmp_path):
    """The publisher's original upload is CSV with unquoted SMILES; the ingested copy is TSV
    with quoted SMILES. Both are in circulation and must load identically."""
    tsv = tmp_path / "ingested.tab"
    tsv.write_text(
        "ID\tX\thERG_at_1uM\thERG_at_10uM\thERG_inhib\n"
        "1\t\"CCO\"\t5.0\t2.45\t0\n"
        "2\t\"CCN\"\t-20.0\t-64.74\t1\n"
    )
    csv = tmp_path / "original.csv"
    csv.write_text(
        "ID,X,hERG_at_1uM,hERG_at_10uM,hERG_inhib\n"
        "1,CCO,5.0,2.45,0\n"
        "2,CCN,-20.0,-64.74,1\n"
    )
    a, b = herg.load(tsv), herg.load(csv)
    assert a.attrs["delimiter"] == "\t" and b.attrs["delimiter"] == ","
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_to_tiers_accepts_a_frame_from_load(tmp_path):
    """to_tiers(df) is the obvious call. It used to fail inside numpy trying to parse a SMILES
    string as a float, because it reached the structure column."""
    f = tmp_path / "h.tab"
    f.write_text(
        "ID\tX\thERG_at_1uM\thERG_at_10uM\thERG_inhib\n"
        "1\tCCO\t5.0\t2.45\t0\n"          # reads as -2.45% inhibition -> tier 0
        "2\tCCN\t-20.0\t-85.0\t1\n"       # 85% inhibition, over the 70 cut -> tier 2
        "3\tCCC\t-10.0\t-45.0\t0\n"       # 45%, between the cuts -> tier 1
        "4\tCCCC\t-15.0\t-64.74\t1\n"     # 64.74% is BELOW the 70 cut -> tier 1, not 2,
    )                                          # even though the file flags it a blocker (<-50)
    df = herg.load(f)
    tiers = herg.to_tiers(df)
    assert list(tiers) == [0, 2, 1, 1]
    # identical to passing the column explicitly
    assert list(tiers) == list(herg.to_tiers(df["herg_at_10um"]))


def test_to_tiers_rejects_a_frame_with_no_inhibition_column():
    bad = pd.DataFrame({"X": ["CCO"], "something_else": [1.0]})
    with pytest.raises(ValueError, match="no inhibition column"):
        herg.to_tiers(bad)
