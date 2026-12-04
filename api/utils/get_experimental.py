from __future__ import annotations

import math

import pandas as pd
from typing import Any

from rdkit import Chem, rdBase

try:
    from webKinPred.config_docker import KM_CSV, KCAT_CSV
except ImportError:
    from webKinPred.config_local import KM_CSV, KCAT_CSV

blocker = rdBase.BlockLogs()


def smiles_to_inchi(smiles: str) -> str | None:
    if not isinstance(smiles, str):
        return None
    if "InChI=" in smiles:
        return smiles
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None
    except Exception:
        return None
    return Chem.MolToInchi(mol) if mol else None


def lookup_experimental(
    prot_seqs: list[str],
    substrates: list[str],
    param_type: str = "Km",
) -> list[dict[str, Any]]:
    """
    Quick lookup of one experimental datum.

    Parameters
    ----------
    prot_seq : str
        Full amino-acid sequence (must match exactly).
    substrate_inchi : str
        Standard InChI of the substrate.
    param_type : str
        Either "Km" or "kcat" (case-insensitive).

    Returns
    -------
    dict
        At minimum {'found': False}.
        If True, the dict contains every column present in the CSV
        for the *first* matching row.
    """

    if param_type not in {"Km", "kcat", "both"}:
        raise ValueError("param_type must be 'Km', 'kcat', or 'both'")

    if param_type == "Km":
        csv_path = KM_CSV
    elif param_type == "kcat":
        csv_path = KCAT_CSV
    else:  # both
        results_km = lookup_experimental(prot_seqs, substrates, "Km")
        results_kcat = lookup_experimental(prot_seqs, substrates, "kcat")
        # join lists of dicts
        all_results: list[dict[str, Any]] = []
        for res_km, res_kcat in zip(results_km, results_kcat):
            all_results.append(res_kcat)
            all_results.append(res_km)
        return all_results

    df = pd.read_csv(csv_path)

    # Filtering the whole table once per pair took 96 s for 19,433 pairs (4 December),
    # longer than the 100 s a request may take behind Cloudflare. One pass records the
    # first row of each (InChI, sequence) pair, which is the row that filter returned.
    # Only string pairs are indexed; anything else is still matched by the filter.
    first_rows: dict[tuple[str, str], int] = {}
    for position, key in enumerate(zip(df["substrate_inchi"], df["protein_sequence"])):
        if isinstance(key[0], str) and isinstance(key[1], str):
            first_rows.setdefault(key, position)
    inchis: dict[str, str | None] = {}

    results: list[dict[str, Any]] = []
    for idx, (prot_seq, substrate) in enumerate(zip(prot_seqs, substrates)):
        if isinstance(substrate, str):
            if substrate not in inchis:
                inchis[substrate] = smiles_to_inchi(substrate)
            substrate_inchi = inchis[substrate]
        else:
            substrate_inchi = smiles_to_inchi(substrate)
        if substrate_inchi is None or "InChI=" not in substrate_inchi:
            results.append({"found": False, "idx": idx})
            continue
        if isinstance(prot_seq, str):
            position = first_rows.get((substrate_inchi, prot_seq))
            row = None if position is None else df.iloc[position]
        else:
            df_subset = df[df["substrate_inchi"] == substrate_inchi]
            df_subset = df_subset[df_subset["protein_sequence"] == prot_seq]
            row = None if df_subset.empty else df_subset.iloc[0]
        if row is None:
            results.append({"found": False, "idx": idx})
            continue

        # Blank CSV cells arrive as NaN. A request's specification is stored as JSON
        # and checksummed with allow_nan=False, so a matched row with a blank field
        # (an SD, pH or mutation, for example) made the whole submission fail
        # (22 November). The Extra Information text treats None and NaN alike.
        result = {
            key: None if isinstance(value, float) and math.isnan(value) else value
            for key, value in row.to_dict().items()
        }
        result["found"] = True
        result["idx"] = idx
        results.append(result)
    return results
