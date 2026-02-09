"""
Tests for data preparation utilities.

Validates the helper functions used in LibriTTS data preparation,
including set splitting and file skip detection.
"""

import os
import tempfile

from src.data.libritts_prepare import _skip_if_done, _split_sets


def test_skip_if_done_all_exist():
    """Returns True when all files exist."""
    with tempfile.NamedTemporaryFile(delete=False) as f1, \
         tempfile.NamedTemporaryFile(delete=False) as f2:
        try:
            assert _skip_if_done(f1.name, f2.name) is True
        finally:
            os.unlink(f1.name)
            os.unlink(f2.name)


def test_skip_if_done_missing():
    """Returns False when any file is missing."""
    with tempfile.NamedTemporaryFile(delete=False) as f1:
        try:
            assert _skip_if_done(f1.name, "/nonexistent/path.json") is False
        finally:
            os.unlink(f1.name)


def test_split_sets_ratio():
    """Verifies that split_sets respects the split ratio."""
    items = [f"item_{i}" for i in range(100)]
    result = _split_sets(items.copy(), [80, 10, 10])
    assert len(result["train"]) == 80
    assert len(result["valid"]) == 10
    assert len(result["test"]) == 10


def test_split_sets_no_overlap():
    """Verifies that splits don't overlap."""
    items = [f"item_{i}" for i in range(50)]
    result = _split_sets(items.copy(), [60, 20, 20])
    all_items = set(result["train"]) | set(result["valid"]) | set(result["test"])
    total = len(result["train"]) + len(result["valid"]) + len(result["test"])
    assert len(all_items) == total
