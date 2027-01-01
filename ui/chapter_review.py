"""Chapter-wide proofreading without switching the active editor page until requested."""
from __future__ import annotations

import os.path as osp

from qtpy.QtCore import QPoint, Qt, QSize
from qtpy.QtGui import QIcon, QKeySequence, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QShortcut, QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)

from utils.chapter_review import ChapterReview
from .review_canvas import ReviewCanvas, read_preview


def _icon(path, dark):
    ink = "#f6f3f3" if dark else "#333033"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{path}" stroke="{ink}" fill="none" stroke-width="1.7" '
           'stroke-linejoin="round" stroke-linecap="round"/></svg>')
    image = QPixmap(40, 40)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    image.setDevicePixelRatio(2)
    return QIcon(image)


def _style(dark):
    bg, surface, field, ink, muted, line, selected, accent, warning = (
        ("#262527", "#302f31", "#3e3c3f", "#f8f6f6", "#c2bec0", "#49474a", "#5d303a", "#ff91a3", "#ffc16e")
        if dark else
        ("#f4f3f3", "#ffffff", "#e8e6e7", "#201e20", "#646064", "#dedbdd", "#f4e4e7", "#951a33", "#995000")
    )
    return f"""
    QDialog#ChapterReview, QDialog#ChapterReview QWidget {{
        background: transparent; color: {ink}; font-size: 14px;
    }}
    QDialog#ChapterReview {{ background: {bg}; }}
    QDialog#ChapterReview QFrame#inspector {{ background: {surface}; }}
    QDialog#ChapterReview QLabel#heading {{ font-size: 17px; font-weight: 600; }}
    QDialog#ChapterReview QLabel#muted {{ color: {muted}; font-size: 13px; }}
    QDialog#ChapterReview QLabel#warning {{ color: {warning}; font-size: 13px; }}
    QDialog#ChapterReview QPushButton {{
        background: transparent; border: 1px solid transparent; padding: 5px 8px;
        border-radius: 8px; min-height: 18px; font-size: 13px;
    }}
    QDialog#ChapterReview QPushButton:hover {{ background: {field}; }}
    QDialog#ChapterReview QPushButton:checked {{ background: {selected}; color: {accent}; }}
    QDialog#ChapterReview QPushButton:disabled {{ color: {muted}; }}
    QDialog#ChapterReview QFrame#segment {{ background: {field}; border-radius: 10px; }}
    QDialog#ChapterReview QPushButton#tool:checked {{ background: transparent; }}
    QDialog#ChapterReview QPushButton#tool:hover {{ background: {field}; }}
    QDialog#ChapterReview QFrame#segment QPushButton {{ min-width: 78px; padding: 4px 9px; }}
    QDialog#ChapterReview QFrame#segment QPushButton:checked {{
        background: {surface}; color: {ink}; border: 1px solid {line}; font-weight: 600;
    }}
    QDialog#ChapterReview QPushButton#edit {{
        background: #981935; color: white; font-weight: 600; min-height: 26px; font-size: 15px;
    }}
    QDialog#ChapterReview QPushButton#edit:hover {{ background: #b52344; }}
    QDialog#ChapterReview QPushButton#edit:disabled {{ background: {field}; color: {muted}; }}
    QDialog#ChapterReview QLineEdit {{ border: 1px solid transparent; border-radius: 9px;
        background: {field}; padding: 6px 9px; min-height: 20px; }}
    QDialog#ChapterReview QListWidget, QDialog#ChapterReview QPlainTextEdit {{
        border: 1px solid transparent; outline: none; border-radius: 8px; padding: 0;
    }}
    QDialog#ChapterReview QPlainTextEdit {{ font-size: 16px; selection-background-color: #981935; selection-color: white; }}
    QDialog#ChapterReview QListWidget::item {{ padding: 9px 7px; border-radius: 9px; }}
    QDialog#ChapterReview QListWidget::item:hover {{ background: {field}; }}
    QDialog#ChapterReview QListWidget::item:selected {{ background: {selected}; color: {accent}; }}
    QDialog#ChapterReview QPushButton:focus, QDialog#ChapterReview QLineEdit:focus,
    QDialog#ChapterReview QListWidget:focus {{ border: 1px solid {accent}; }}
    QDialog#ChapterReview QFrame#rule, QDialog#ChapterReview QSplitter::handle {{ background: {line}; }}
    """


class ChapterReviewDialog(QDialog):
    def __init__(self, project, profile, dark, parent=None):
        super().__init__(parent)
        self.setObjectName("ChapterReview")
        self.setWindowTitle(self.tr("Chapter Review"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.setStyleSheet(_style(dark))
        self.dark = dark
        self.project = project
        self.snapshot = ChapterReview(project.pages, project.translation_glossary, profile)
        self.target = None
        self.page = -1
        self.canvas = ReviewCanvas(dark)
        self._build()
        for i, name in enumerate(self.snapshot.names):
            count = self.snapshot.counts[i]
            desc = self.tr("1 issue") if count == 1 else self.tr("{0} issues").format(count)
            item = QListWidgetItem(self.tr("Page {0}").format(i + 1) + "\n" + desc)
            item.setSizeHint(QSize(135, 90))
            item.setToolTip(name)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.pages.addItem(item)
        self.pages.setCurrentRow(self.snapshot.names.index(project.current_img)
                                 if project.current_img in self.snapshot.names else 0)
        self._thumbnails()
        for key, fn in [("F8", lambda: self._step(True)), ("Shift+F8", lambda: self._step(False)),
                        ("Ctrl+0", self.canvas.fit), ("Ctrl+=", lambda: self.canvas.scale_by(1.25)),
                        ("Ctrl+-", lambda: self.canvas.scale_by(.8))]:
            QShortcut(QKeySequence(key), self).activated.connect(fn)
        size = self.screen().availableGeometry()
        self.resize(min(1500, int(size.width() * .94)), min(940, int(size.height() * .90)))

    def _button(self, layout, text, slot, tip="", toggle=False):
        button = QPushButton(text)
        glyphs = {
            "◧": "M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2ZM9 4v16M5 8h1M5 11h1M5 14h1",
            "◨": "M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2ZM15 4v16M18 8h1M18 11h1M18 14h1",
            "❮": "M15 6l-6 6 6 6", "❯": "M9 6l6 6-6 6",
            "−": "M5 12h14", "+": "M5 12h14M12 5v14",
        }
        if text in glyphs:
            button.setText("")
            button.setIcon(_icon(glyphs[text], self.dark))
            button.setIconSize(QSize(20, 20))
            button.setMinimumWidth(38)
            button.setObjectName("tool")
        button.setAutoDefault(False)
        button.setCheckable(toggle)
        button.setToolTip(tip or text)
        button.setAccessibleName(tip or text)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return button

    def _label(self, layout, text, role=""):
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setObjectName(role)
        label.setText(text)
        layout.addWidget(label)
        return label

    def _rule(self, layout):
        rule = QFrame()
        rule.setObjectName("rule")
        rule.setFixedHeight(1)
        layout.addWidget(rule)

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 10, 12, 10)
        bar.setSpacing(3)
        outer.addLayout(bar)
        self._rule(outer)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        outer.addWidget(split, 1)
        self._rule(outer)
        footer = QHBoxLayout()
        footer.setContentsMargins(16, 5, 12, 5)
        outer.addLayout(footer)

        left = QWidget()
        left.setMinimumWidth(160)
        sidebar = QVBoxLayout(left)
        sidebar.setContentsMargins(10, 15, 10, 8)
        self.search = QLineEdit()
        self.search.setPlaceholderText(self.tr("Find a page"))
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip(self.tr("Search filenames, page numbers or dialogue"))
        sidebar.addWidget(self.search)
        page_header = QHBoxLayout()
        sidebar.addLayout(page_header)
        self._label(page_header, self.tr("Pages  {0}").format(len(self.snapshot.names)))
        page_header.addStretch()
        self.issues_only = self._button(page_header, self.tr("Issues"), self._filter,
                                        self.tr("Only pages with flagged text"), True)
        self._rule(sidebar)
        self.pages = QListWidget()
        self.pages.setAccessibleName(self.tr("Pages"))
        self.pages.setIconSize(QSize(54, 76))
        self.pages.setSpacing(2)
        self.pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages.setUniformItemSizes(True)
        sidebar.addWidget(self.pages, 1)
        split.addWidget(left)
        split.addWidget(self.canvas)

        right = QFrame()
        right.setObjectName("inspector")
        right.setMinimumWidth(230)
        inspector = QVBoxLayout(right)
        inspector.setContentsMargins(14, 12, 14, 16)
        inspector.setSpacing(7)
        heading = QHBoxLayout()
        inspector.addLayout(heading)
        self.title = self._label(heading, self.tr("Dialogue"), "heading")
        heading.addStretch()
        self.flagged_only = self._button(heading, self.tr("Issues"), self._filter_blocks,
                                         self.tr("Only flagged blocks on this page"), True)
        self.dialogue = QListWidget()
        self.dialogue.setAccessibleName(self.tr("Dialogue"))
        self.dialogue.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dialogue.setTextElideMode(Qt.TextElideMode.ElideRight)
        inspector.addWidget(self.dialogue, 3)
        self._rule(inspector)
        self.source = self._text_area(inspector, self.tr("Source"))
        self.translation = self._text_area(inspector, self.tr("Translation"))
        self.warning = self._label(inspector, "", "warning")
        self.warning.setWordWrap(True)
        self.warning.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.edit = self._button(inspector, self.tr("Edit in canvas") + "    ↗", self._edit)
        self.edit.setObjectName("edit")
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([208, 900, 302])

        self.sidebar_toggle = self._button(bar, "◧", left.setVisible, self.tr("Show or hide pages"), True)
        self.sidebar_toggle.setChecked(True)
        bar.addSpacing(8)
        title = QVBoxLayout()
        title.setSpacing(0)
        name = osp.basename(osp.normpath(self.project.directory))
        self.project_name = self._label(title, self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 170), "heading")
        self.project_name.setToolTip(name)
        self._label(title, self.tr("Chapter Review"), "muted")
        bar.addLayout(title)
        bar.addStretch()
        group = QFrame()
        group.setObjectName("segment")
        modes = QHBoxLayout(group)
        modes.setContentsMargins(3, 3, 3, 3)
        modes.setSpacing(2)
        self.modes = QButtonGroup(self)
        for i, text in enumerate([self.tr("Compare"), self.tr("Wipe"), self.tr("Result")]):
            btn = self._button(modes, text, lambda _, n=i: self.canvas.set_mode(n), toggle=True)
            symbol = ("M4 7h12v14H4zM8 7V3h12v14h-4", "M3 5h18v14H3zM12 2v20M6 12h12",
                      "M4 3h16v18H4zM8 12l3 3 5-6")[i]
            btn.setIcon(_icon(symbol, self.dark))
            self.modes.addButton(btn, i)
            btn.setChecked(i == 0)
        bar.addWidget(group)
        bar.addStretch()
        self._button(bar, "−", lambda: self.canvas.scale_by(.8), self.tr("Zoom out"))
        self.percent = self._label(bar, "100%")
        self.percent.setMinimumWidth(48)
        self.percent.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.zoomChanged.connect(lambda x: self.percent.setText(f"{x}%"))
        self._button(bar, "+", lambda: self.canvas.scale_by(1.25), self.tr("Zoom in"))
        self._button(bar, self.tr("Fit"), self.canvas.fit)
        self._button(bar, self.tr("Export"), self._export, self.tr("Export chapter review as CSV"))
        self.inspector_toggle = self._button(bar, "◨", right.setVisible, self.tr("Show or hide dialogue"), True)
        self.inspector_toggle.setChecked(True)
        self.location = self._label(footer, "", "muted")
        self.location.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        footer.setStretch(0, 1)
        self._label(footer, self.tr("{0} flagged blocks").format(len(self.snapshot.flagged)), "muted")
        for forward in (False, True):
            btn = self._button(footer, "❯" if forward else "❮", lambda _, f=forward: self._step(f),
                               self.tr("Next issue (F8)") if forward else self.tr("Previous issue (Shift+F8)"))
            btn.setEnabled(bool(self.snapshot.flagged))
        self.pages.currentRowChanged.connect(self._show_page)
        self.pages.verticalScrollBar().valueChanged.connect(self._thumbnails)
        self.dialogue.currentRowChanged.connect(self._show_block)
        self.dialogue.itemDoubleClicked.connect(self._edit)
        self.search.textChanged.connect(self._filter)
        self.canvas.blockClicked.connect(self._select)

    def _text_area(self, layout, label):
        row = QHBoxLayout()
        layout.addLayout(row)
        self._label(row, label, "heading")
        row.addStretch()
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setAccessibleName(label)
        text.setMinimumHeight(42)
        text.setMaximumHeight(130)
        self._button(row, self.tr("Copy"), lambda: QApplication.clipboard().setText(text.toPlainText()))
        layout.addWidget(text, 1)
        return text

    def _thumbnails(self):
        # Decode a bounded thumbnail strip, including sparse search results.
        top = max(0, self.pages.indexAt(QPoint(8, 6)).row())
        remaining = max(6, self.pages.viewport().height() // 90 + 3)
        for i in range(top, self.pages.count()):
            item = self.pages.item(i)
            if item.isHidden():
                continue
            if item.icon().isNull():
                preview, _ = read_preview(osp.join(self.project.directory, self.snapshot.names[i]), 152)
                pixmap = QPixmap.fromImage(preview)
                icon = QIcon(pixmap)
                icon.addPixmap(pixmap, QIcon.Mode.Selected)
                item.setIcon(icon)
            remaining -= 1
            if not remaining:
                break

    def showEvent(self, event):
        super().showEvent(event)
        self._thumbnails()

    def _filter(self):
        query = self.search.text().strip().casefold()
        visible = []
        for i, name in enumerate(self.snapshot.names):
            match = (not query or query in name.casefold() or query == str(i + 1) or
                     any(query in r.source.casefold() or query in r.translation.casefold()
                         for r in self.snapshot.blocks[i]))
            match = match and (not self.issues_only.isChecked() or bool(self.snapshot.counts[i]))
            self.pages.item(i).setHidden(not match)
            if match:
                visible.append(i)
        if self.page not in visible:
            self.pages.setCurrentRow(visible[0] if visible else -1)
        self._thumbnails()

    def _show_page(self, page):
        self.page = page
        self.dialogue.clear()
        self._show_block(-1)
        if page < 0:
            self.title.setText(self.tr("Dialogue"))
            self.location.setText(self.tr("No matching pages"))
            self.canvas.clear()
            return
        name = self.snapshot.names[page]
        rows = self.snapshot.blocks[page]
        self.location.setText(self.tr("Page {0} of {1}").format(page + 1, len(self.snapshot.names)) + "    " + name)
        self.title.setText(self.tr("Dialogue  {0}").format(len(rows)))
        self.canvas.load(osp.join(self.project.directory, name), self.project.get_result_path(name), rows)
        for i, row in enumerate(rows):
            snippet = " ".join((row.translation or row.source).split()) or self.tr("Empty")
            flag = "⚠ " if row.issues else ""
            item = QListWidgetItem(f"{i+1:02d}    {flag}{snippet}")
            item.setToolTip("\n".join(row.issues) or snippet)
            self.dialogue.addItem(item)
        self._filter_blocks()

    def _filter_blocks(self):
        if self.page < 0:
            return
        visible = []
        for index, row in enumerate(self.snapshot.blocks[self.page]):
            hide = self.flagged_only.isChecked() and not row.issues
            self.dialogue.item(index).setHidden(hide)
            if not hide:
                visible.append(index)
        if self.dialogue.currentRow() not in visible:
            self.dialogue.setCurrentRow(visible[0] if visible else -1)

    def _select(self, index):
        if self.dialogue.item(index).isHidden():
            self.flagged_only.setChecked(False)
            self._filter_blocks()
        self.dialogue.setCurrentRow(index)

    def _show_block(self, index):
        row = self.snapshot.blocks[self.page][index] if self.page >= 0 and index >= 0 else None
        self.source.setPlainText(row.source if row else "")
        self.translation.setPlainText(row.translation if row else "")
        self.edit.setEnabled(bool(row))
        self.canvas.select(index)
        issues = row.issues if row else ()
        self.warning.setToolTip("\n".join(issues))
        self.warning.setText(("⚠  " + issues[0] + (f"  (+{len(issues)-1})" if len(issues) > 1 else ""))
                             if issues else ("" if row else self.tr("No matching dialogue")))

    def _step(self, forward):
        target = self.snapshot.adjacent(self.page, self.dialogue.currentRow(), forward)
        if target:
            page, index = target
            if self.pages.item(page).isHidden():
                self.search.clear()
            self.pages.setCurrentRow(page)
            self._select(index)

    def _edit(self):
        if self.page >= 0 and self.dialogue.currentRow() >= 0:
            self.target = self.snapshot.names[self.page], self.dialogue.currentRow()
            self.accept()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Export review"),
                                              osp.join(self.project.directory, "review.csv"), "CSV (*.csv)")
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8-sig") as file:
                    self.snapshot.write_report(file)
            except OSError as exc:
                QMessageBox.warning(self, self.tr("Export failed"), str(exc))
