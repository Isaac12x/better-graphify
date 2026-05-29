from __future__ import annotations

from typing import Any

import pytest

_ANALYZE_WARNING_FILTERS = (
    "ignore:Tensorflow not installed; ParametricUMAP will be unavailable:ImportWarning:umap",
    "ignore:Please import `random` from the `scipy\\.sparse` namespace.*:"
    "DeprecationWarning:hyppo\\.independence\\.hhg",
    "ignore:The keyword argument 'nopython=False' was supplied.*:Warning:numba\\.core\\.decorators",
)


def _item_filename(item: Any) -> str:
    item_path = getattr(item, "path", None)
    if item_path is not None:
        return getattr(item_path, "name", str(item_path))
    if hasattr(item, "fspath"):
        return item.fspath.basename
    return ""


def pytest_collection_modifyitems(items: list[Any]) -> None:
    for item in items:
        if _item_filename(item) != "test_analyze.py":
            continue
        for warning_filter in _ANALYZE_WARNING_FILTERS:
            item.add_marker(pytest.mark.filterwarnings(warning_filter))
