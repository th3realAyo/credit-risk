"""The committed notebook must be valid and saved from a clean top-to-bottom run."""

from pathlib import Path

import nbformat
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "credit_risk.ipynb"


@pytest.fixture(scope="module")
def notebook():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def code_cells(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


def test_no_error_outputs(notebook):
    errors = [
        (i, o.get("ename"))
        for i, cell in enumerate(notebook.cells)
        for o in cell.get("outputs", [])
        if o.output_type == "error"
    ]
    assert not errors, f"cells with errors: {errors}"


def test_executed_in_order(notebook):
    counts = [c.execution_count for c in code_cells(notebook)]
    assert counts == list(range(1, len(counts) + 1)), (
        "restart the kernel and run all cells before committing"
    )


def test_no_local_paths_leak_into_outputs(notebook):
    text = nbformat.writes(notebook)
    assert "C:\\\\Users" not in text and "/home/" not in text
