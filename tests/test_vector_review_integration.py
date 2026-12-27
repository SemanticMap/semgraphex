"""Runner regressions for empty PPMI and numerical preflight edge cases."""
from dataclasses import replace
import shutil
import numpy as np
import pytest
from scipy import sparse
pytest.importorskip("duckdb")
from test_text_joint_catalog import database, runs
from test_vector_stage_b import prepared, cfg
from semmap_haken.vector_research.svd_runner import (
    run_stage_b, verify_b, load_variant, _submatrix_reference, estimate_resources)
from semmap_haken.vector_research.svd_config import SVDConfig


def test_zero_ppmi_has_explicit_completed_status_and_resumes(prepared, tmp_path):
    a, _ = prepared
    out = tmp_path / "empty-b"
    config = replace(cfg(), shift=1e10)
    report = run_stage_b(a, out, config=config, device="cpu", threads=2)
    assert report["data_status"] == "no_positive_ppmi"
    assert report["evidence_status"] == "not_tested"
    for key, value in report["variants"].items():
        assert value["ppmi"]["nnz"] == 0
        assert value["factor_audit"]["skipped"]
        assert not value["factor_audit"]["numerical_pass"]
        assert not (out / "factors" / key / "svd_factors.npz").exists()
    assert verify_b(out) == report
    with pytest.raises(ValueError, match="numerical gate"):
        load_variant(out, .75, 1, .5)
    assert run_stage_b(a, out, config=config, device="cpu", threads=1, resume=True) == report
    (out / "COMPLETED").unlink()
    shutil.rmtree(out / "embeddings" / "beta_0p75")
    restored = run_stage_b(a, out, config=config, device="cpu", threads=2, resume=True)
    assert restored["data_status"] == "no_positive_ppmi"
    assert verify_b(out) == restored


def test_reference_nonempty_when_top_degree_intersection_empty():
    x = np.zeros((328, 328), dtype=np.float64)
    x[:128, 128:] = 1.
    x[128:, :128] = 1.
    ref = _submatrix_reference(sparse.csr_matrix(x), cfg(), "cpu", 2)
    assert ref["selection"] == "selected_row_support_fallback"
    assert ref["nnz"] > 0 and ref["cpu_relative_singular_error"] < 1e-10


def test_resource_guards_account_for_dtype():
    a = estimate_resources((51787, 51787), 14277031, 8997185, SVDConfig())
    b = estimate_resources((51787, 51787), 14277031, 8997185, SVDConfig(dtype="float64"))
    assert a["numerical_itemsize"] == 4 and b["numerical_itemsize"] == 8
    assert b["estimated_gpu_bytes"] > a["estimated_gpu_bytes"]
    assert b["estimated_cpu_bytes"] > a["estimated_cpu_bytes"]
    assert a["sketch_width"] == 320
