"""Real Qt controls with temporary on-disk proofs. No model downloads required."""
from types import SimpleNamespace

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtTest import QTest

from ui.chapter_review import ChapterReviewDialog


@pytest.fixture(params=[False, True], ids=["light", "dark"])
def review(tmp_path, qt_application, request):
    page = QImage(200, 360, QImage.Format.Format_RGB32)
    page.fill(Qt.GlobalColor.white)
    for filename in ("1.png", "2.png", "3.png", "saved-1.png"):
        assert page.save(str(tmp_path / filename))

    def line(y, target):
        return SimpleNamespace(text=["Train"], translation=target, xyxy=[40, y, 110, y+40])

    project = SimpleNamespace(
        directory=str(tmp_path), current_img="1.png", translation_glossary=[],
        pages={"1.png": [line(20, "Zug"), line(140, "")],
               "2.png": [line(30, "Treno")], "3.png": [line(25, "")]},
        get_result_path=lambda name: str(tmp_path / ("saved-" + name)),
    )
    dialog = ChapterReviewDialog(project, "dialogue", request.param)
    dialog.resize(960, 600)
    dialog.show()
    qt_application.processEvents()
    yield dialog
    dialog.close()
    dialog.deleteLater()


def test_search_jump_to_issue_and_edit_without_changing_active_page(review):
    review.search.setText("Treno")
    assert review.page == 1
    assert review.canvas.images[1].isNull()
    assert not review.canvas.grab().isNull()
    review._step(True)
    assert review.search.text() == ""
    assert review.page == 2
    assert review.source.toPlainText() == "Train"
    review._step(False)
    assert review.page == 0 and review.dialogue.currentRow() == 1
    review._step(False)
    review.edit.click()
    assert review.target == ("3.png", 0)
    assert review.project.current_img == "1.png"


def test_filter_without_matches_and_restore(review):
    review.search.setText("missing")
    assert review.page == -1 and not review.edit.isEnabled()
    assert review.canvas.images[0].isNull()
    review.search.clear()
    review.issues_only.click()
    assert review.pages.item(1).isHidden()
    review.flagged_only.click()
    assert review.dialogue.currentRow() == 1 and review.dialogue.item(0).isHidden()
    review.reject()
    assert review.target is None


def test_proof_hit_testing_zoom_and_wipe(review):
    canvas = review.canvas
    for side, pane in enumerate(canvas._panes()):
        box = canvas._box(1, side, canvas._paper(pane))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
        assert review.dialogue.currentRow() == 1
        review.dialogue.setCurrentRow(0)
    canvas.scale_by(2)
    assert canvas.zoom == 2
    canvas.fit()
    assert canvas.zoom == 1
    review.modes.button(1).click()
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    assert canvas.wipe > 0.5
    review.modes.button(2).click()
    assert canvas.mode == 2 and not canvas.grab().isNull()
