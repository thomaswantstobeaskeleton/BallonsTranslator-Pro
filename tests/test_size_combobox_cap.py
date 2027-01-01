from ui.custom_widget.combobox import SizeComboBox


def test_value_clamps_to_max():
    box = SizeComboBox([1, 300], 'font_size')
    box.setCurrentText("99999")
    assert box.value() == 300, f"Expected 300, got {box.value()}"


def test_value_clamps_to_min():
    box = SizeComboBox([10, 300], 'font_size')
    box.setCurrentText("-50")
    assert box.value() == 10, f"Expected 10, got {box.value()}"


def test_value_within_range_passes_through():
    box = SizeComboBox([1, 300], 'font_size')
    box.setCurrentText("42")
    assert box.value() == 42, f"Expected 42, got {box.value()}"


def test_setvalue_clamps():
    box = SizeComboBox([1, 300], 'font_size')
    box.setValue(500)
    assert box.value() == 300, f"Expected 300 after setValue(500), got {box.value()}"


def test_change_by_delta_respects_max():
    box = SizeComboBox([1, 300], 'font_size')
    box.setValue(250)
    box.changeByDelta(100, multiplier=1.0)
    assert box.value() == 300, f"Expected 300, got {box.value()}"
