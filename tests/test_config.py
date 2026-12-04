"""Tests for pulse.config."""

from dataclasses import fields

from pulse.config import DEFAULT_CONFIG, SimConfig


def _iter_numbers(value: object):
    """Yield every numeric leaf value inside scalars or nested tuples."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        yield value
    elif isinstance(value, tuple):
        for item in value:
            yield from _iter_numbers(item)


def test_config_loads_and_all_values_positive():
    """Config instantiates cleanly and every configured numeric parameter is > 0."""
    cfg = SimConfig()
    assert cfg == DEFAULT_CONFIG

    config_fields = fields(cfg)
    assert len(config_fields) > 0

    for field in config_fields:
        raw_value = getattr(cfg, field.name)
        numbers = list(_iter_numbers(raw_value))
        assert len(numbers) > 0, f"{field.name} must contain numeric values"
        for num in numbers:
            assert num > 0, f"{field.name} has non-positive value: {num}"
