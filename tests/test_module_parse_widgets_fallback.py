from ui.module_parse_widgets import ParamWidget


def test_unknown_param_type_falls_back_to_line_editor():
    """A param dict with an unrecognised 'type' should not crash; it should fall back to a line editor."""
    params = {
        'weird_param': {
            'type': 'unknown_future_type',
            'value': 'fallback_test',
            'description': 'A param with a type the UI does not yet know about.'
        }
    }
    # Should not raise ValueError anymore (fix #904)
    w = ParamWidget(params)
    assert w is not None


def test_selector_with_missing_options_falls_back():
    """A selector param whose 'options' list is missing should not crash."""
    params = {
        'model path': {
            'type': 'selector',
            # Deliberately no 'options' key to simulate fresh install with empty CKPT_LIST
            'value': 'data/models/default.pt',
            'display_name': 'Model path'
        }
    }
    w = ParamWidget(params)
    assert w is not None
