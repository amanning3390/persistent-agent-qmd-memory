"""Tests for QMD Memory package."""

import pytest


def test_version():
    """Test package version is defined."""
    from qmd_memory import __version__
    assert __version__ == "0.1.0"


def test_imports():
    """Test main exports are importable."""
    from qmd_memory import (
        main,
        TokenOptimizer,
        Memory,
        InsightsCache,
        IdempotentWriter,
        IdempotentConfig,
        QMDWrapper,
    )
    assert main is not None
