"""Tests for the holdings-ticket parser in ``scripts/nepse_holdings.py``.

The script builds a ``PortfolioContext`` from this string, so a parser bug
would silently size every ticket for the wrong book.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "nepse_holdings.py"
    spec = importlib.util.spec_from_file_location("nepse_holdings_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


holdings = _load_module()


def test_parses_a_comma_separated_book():
    assert holdings.parse_holdings("ADBL=103, NABIL=80,PMli=1") == {
        "ADBL": 103,
        "NABIL": 80,
        "PMLI": 1,
    }


def test_blank_items_are_ignored():
    assert holdings.parse_holdings(" NABIL=80 , ") == {"NABIL": 80}


@pytest.mark.parametrize("raw", ["NABIL", "NABIL=", "NABIL=-5", "NABIL=8.5", "=10"])
def test_rejects_malformed_items(raw):
    with pytest.raises(SystemExit):
        holdings.parse_holdings(raw)


def test_rejects_an_empty_book():
    with pytest.raises(SystemExit):
        holdings.parse_holdings(" , ")
