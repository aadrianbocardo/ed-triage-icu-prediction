"""Tests use fake data only."""

from src.common import describe_error


def test_describe_error_hides_message():
    try:
        raise ValueError("could not convert row: FAKE_ID_123")
    except ValueError as error:
        text = describe_error(error)
    assert "FAKE_ID_123" not in text
    assert "ValueError at test_common.py:" in text
