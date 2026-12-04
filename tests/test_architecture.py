"""Architecture boundary tests for the pure-Python pulse package."""

import ast
from pathlib import Path

PULSE_DIR = Path(__file__).resolve().parent.parent / "pulse"
FORBIDDEN_IMPORTS = {"streamlit", "fastapi", "uvicorn", "httpx"}


def test_pulse_is_pure_python_without_ui_api_or_print():
    """Ensure pulse/ has no UI/API imports and uses logging instead of print."""
    py_files = sorted(PULSE_DIR.rglob("*.py"))
    assert len(py_files) > 0

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in FORBIDDEN_IMPORTS, (
                        f"{path.name} must not import {root_pkg}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0]
                assert root_pkg not in FORBIDDEN_IMPORTS, (
                    f"{path.name} must not import {root_pkg}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", (
                    f"{path.name} must use logging instead of print()"
                )
