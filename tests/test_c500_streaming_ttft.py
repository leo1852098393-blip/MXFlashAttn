from scripts.run_c500_streaming_ttft import _chunks


def test_chunks_preserve_items_and_limit_concurrent_wave_size():
    items = [str(index) for index in range(10)]

    waves = _chunks(items, 4)

    assert waves == [
        ["0", "1", "2", "3"],
        ["4", "5", "6", "7"],
        ["8", "9"],
    ]
    assert [item for wave in waves for item in wave] == items


def test_chunks_rejects_non_positive_size():
    import pytest

    with pytest.raises(ValueError):
        _chunks(["request"], 0)
