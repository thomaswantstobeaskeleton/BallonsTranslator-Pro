from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication, QMessageBox

from ui.model_package_selector_dialog import ModelPackageSelectorDialog


def _confirm_selection():
    prompt = QApplication.activeModalWidget()
    if isinstance(prompt, QMessageBox):
        prompt.button(QMessageBox.StandardButton.Yes).click()


def test_download_allows_advanced_only_with_confirmation():
    dialog = ModelPackageSelectorDialog()
    dialog._advanced_mode_checkbox.setChecked(True)
    dialog._checkboxes["core"].setChecked(False)
    dialog._checkboxes["advanced_ocr"].setChecked(True)

    QTimer.singleShot(0, _confirm_selection)
    dialog._on_download()
    assert dialog.result() == dialog.DialogCode.Accepted

    assert dialog.get_selected_package_ids() == ["advanced_ocr"]


def test_download_defaults_to_core_when_none_selected():
    dialog = ModelPackageSelectorDialog()
    dialog._advanced_mode_checkbox.setChecked(True)
    dialog._checkboxes["core"].setChecked(False)
    dialog._checkboxes["advanced_ocr"].setChecked(False)

    dialog._on_download()

    assert dialog.get_selected_package_ids() == ["core"]
