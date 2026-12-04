import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
from django.test import override_settings

from api.utils import get_experimental


def filtered_lookup(prot_seqs, substrates, csv_path):
    """The lookup before 4 December: the whole table filtered once per pair."""
    df = pd.read_csv(csv_path)
    results = []
    for idx, (prot_seq, substrate) in enumerate(zip(prot_seqs, substrates)):
        substrate_inchi = get_experimental.smiles_to_inchi(substrate)
        if substrate_inchi is None or "InChI=" not in substrate_inchi:
            results.append({"found": False, "idx": idx})
            continue
        df_subset = df[df["substrate_inchi"] == substrate_inchi]
        df_subset = df_subset[df_subset["protein_sequence"] == prot_seq]
        if df_subset.empty:
            results.append({"found": False, "idx": idx})
            continue
        row = df_subset.iloc[0]
        result = {
            key: None if isinstance(value, float) and math.isnan(value) else value
            for key, value in row.to_dict().items()
        }
        result["found"] = True
        result["idx"] = idx
        results.append(result)
    return results


def typed(results):
    return [{key: (type(value).__name__, value) for key, value in r.items()} for r in results]


def test_the_indexed_lookup_returns_exactly_what_the_per_pair_filter_returned(
    tmp_path, monkeypatch
):
    ethanol, acetate = (get_experimental.smiles_to_inchi(s) for s in ("CCO", "CC(=O)O"))
    rows = [
        # The same pair twice: the first row is the one returned.
        ("MKT", ethanol, 1.5, None, 7.0, "P1", 1),
        ("MKT", ethanol, 9.9, "0.2", 6.5, "P2", 0),
        ("MKT", acetate, 2.5, "0.1", None, "P3", 1),
        ("MAA", ethanol, 3.5, None, None, None, 0),
        ("MAA", acetate, None, None, None, "P5", 1),
    ]
    path = tmp_path / "kcat.csv"
    pd.DataFrame(
        rows,
        columns=[
            "protein_sequence",
            "substrate_inchi",
            "kcat_value",
            "kcat_SD",
            "ph",
            "protein_ID",
            "from_brenda",
        ],
    ).to_csv(path, index=False)
    monkeypatch.setattr(get_experimental, "KCAT_CSV", str(path))
    pairs = [
        ("MKT", "CCO"),
        ("MKT", "OCC"),  # another SMILES of the same molecule
        ("MKT", "CC(=O)O"),
        ("MAA", "CCO"),
        ("MAA", "CC(=O)O"),
        ("MAA", acetate),  # InChI given directly
        ("MKT", "CCO"),
        ("MXX", "CCO"),
        ("MKT", "not a molecule"),
        ("MKT", float("nan")),
        (float("nan"), "CCO"),
        (None, "CCO"),
        ("MKT", None),
    ]
    sequences, substrates = (list(column) for column in zip(*pairs))

    indexed = get_experimental.lookup_experimental(sequences, substrates, "kcat")

    expected = filtered_lookup(sequences, substrates, path)
    assert typed(indexed) == typed(expected)
    assert json.dumps(indexed, allow_nan=False) == json.dumps(expected, allow_nan=False)
    assert [r["found"] for r in indexed] == [True] * 7 + [False] * 6
    assert indexed[0]["kcat_value"] == 1.5 and indexed[0]["protein_ID"] == "P1"


def test_the_experimental_lookup_runs_before_the_key_quota_is_reserved():
    # Under execution v2 the reservation locks the key's quota row until the
    # submission commits. A minute-long lookup inside that lock made parallel
    # submissions from one key wait for each other past Cloudflare's 100 s.
    from api.services.job_service import process_job_submission_from_params

    order = []
    params = {
        "targets": ["kcat"],
        "methods": {"kcat": "OmniESI"},
        "handle_long_sequences": "truncate",
        "use_experimental": True,
        "canonicalize_substrates": True,
        "include_similarity_columns": True,
        "disable_gpu_precompute": False,
        "recon_xkg": False,
    }
    dataframe = pd.DataFrame({"Protein Sequence": ["MKT"], "Substrates": ["CCO"]})
    with patch(
        "api.services.job_service.validate_prediction_parameters", return_value=None
    ), patch(
        "api.services.job_service.validate_sequence_handling_option", return_value=None
    ), patch("api.services.job_service.parse_csv_file", return_value=dataframe), patch(
        "api.services.job_service.validate_required_columns_for_methods", return_value=None
    ), patch(
        "api.services.job_service.validate_column_emptiness", return_value=None
    ), patch(
        "api.services.job_service.validate_products_column", return_value=[]
    ), patch(
        "api.services.job_service.get_experimental_results",
        side_effect=lambda *args: order.append("lookup") or {},
    ), patch(
        "api.services.job_service.handle_quota_validation",
        side_effect=lambda *args, **kwargs: order.append("reserve"),
    ), patch(
        "api.services.job_service.create_job_record",
        return_value=SimpleNamespace(public_id="job-1"),
    ), patch(
        "api.services.job_service.create_job_directory", return_value="/tmp/job-1"
    ), patch(
        "api.services.job_service.save_job_input_file"
    ), patch(
        "api.services.job_service.dispatch_prediction_task"
    ), override_settings(EXECUTION_V2_ENABLED=False):
        error, success = process_job_submission_from_params(
            params, MagicMock(), "127.0.0.1", user=MagicMock()
        )
    assert error is None and success["public_id"] == "job-1"
    assert order == ["lookup", "reserve"]
