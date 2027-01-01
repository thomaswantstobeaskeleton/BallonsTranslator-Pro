"""Two proofs, one view transform. No edits or exports happen during comparison."""
from __future__ import annotations

from qtpy.QtCore import QPointF, QRectF, QSize, Qt, Signal
from qtpy.QtGui import QColor, QImage, QImageReader, QPainter, QPen
from qtpy.QtWidgets import QWidget


def read_preview(path, bound):
    reader = QImageReader(str(path))
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > bound:
        reader.setScaledSize(size.scaled(bound, bound, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if image.isNull() and str(path).lower().endswith((".webp", ".jxl", ".avif")):
        # Some Qt installations lack the image plugins used by project exports.
        try:
            from PIL import Image
            if str(path).lower().endswith(".jxl"):
                import pillow_jxl  # noqa: F401
            with Image.open(path) as source:
                size = QSize(*source.size)
                source.thumbnail((bound, bound))
                raw = source.convert("RGBA").tobytes()
                image = QImage(raw, source.width, source.height, source.width * 4,
                               QImage.Format.Format_RGBA8888).copy()
        except (ImportError, OSError, ValueError):
            pass
    return image, size if size.isValid() else image.size()


class ReviewCanvas(QWidget):
    zoomChanged = Signal(int)
    blockClicked = Signal(int)

    def __init__(self, dark, parent=None):
        super().__init__(parent)
        self.dark = dark
        self.mode = 0
        self.images = [QImage(), QImage()]
        self.source_size = QSize()
        self.rows = []
        self.index = -1
        self.wipe = 0.5
        self.drag = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(150, 160)
        self.setAccessibleName(self.tr("Page comparison"))
        self.setToolTip(self.tr("Scroll to zoom. Drag to pan. Double-click to fit. Click a bubble to select it."))
        self.fit()

    def clear(self):
        self.rows, self.index = [], -1
        self.images = [QImage(), QImage()]
        self.source_size = QSize()
        self.fit()

    def load(self, original, result, rows):
        self.rows, self.index = rows, -1
        self.images[0], self.source_size = read_preview(original, 4800)
        self.images[1], _ = read_preview(result, 4800)
        self.fit()

    def fit(self):
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def set_mode(self, index):
        self.mode = index
        self.update()

    def _panes(self):
        area = QRectF(self.rect()).adjusted(12, 38, -12, -16)
        if self.mode != 0:
            return [area]
        w = (area.width() - 14) / 2
        return [QRectF(area.x(), area.y(), w, area.height()),
                QRectF(area.x() + w + 14, area.y(), w, area.height())]

    def _paper(self, pane):
        size = self.source_size if not self.source_size.isEmpty() else self.images[1].size()
        if size.isEmpty():
            return QRectF()
        scale = min(pane.width() / size.width(), pane.height() / size.height()) * self.zoom
        w, h = size.width() * scale, size.height() * scale
        dx = min(max(0., (w - pane.width()) / 2), abs(self.pan.x()))
        dy = min(max(0., (h - pane.height()) / 2), abs(self.pan.y()))
        x = pane.center().x() + (dx if self.pan.x() > 0 else -dx)
        y = pane.center().y() + (dy if self.pan.y() > 0 else -dy)
        return QRectF(x - w / 2, y - h / 2, w, h)

    def _box(self, index, side, paper):
        if self.source_size.isEmpty() or not (0 <= index < len(self.rows)):
            return QRectF()
        row = self.rows[index]
        x, y, right, bottom = row.result if side else row.original
        sx = paper.width() / self.source_size.width()
        sy = paper.height() / self.source_size.height()
        return QRectF(paper.left() + x * sx, paper.top() + y * sy, (right - x) * sx, (bottom - y) * sy)

    def select(self, index):
        self.index = index
        if self.zoom > 1:
            pane = self._panes()[0]
            self.pan = QPointF()
            box = self._box(index, int(self.mode == 2), self._paper(pane))
            if box.isValid():
                self.pan = pane.center() - box.center()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#181719" if self.dark else "#eae9e9"))
        if self.source_size.isEmpty() and self.images[1].isNull():
            p.setPen(QColor("#dfdcdf" if self.dark else "#535154"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.tr("No page to display"))
            p.end()
            return
        ink = QColor("#efedef" if self.dark else "#434144")
        accent = QColor("#a01734")
        panes = self._panes()
        titles = [self.tr("Original"), self.tr("Saved result")]
        center = Qt.AlignmentFlag.AlignCenter
        for i, pane in enumerate(panes):
            paper = self._paper(pane)
            p.setPen(ink)
            title = titles[i] if self.mode == 0 else (self.tr("Original     ↔     Saved result") if self.mode == 1 else titles[1])
            p.drawText(QRectF(pane.left(), 0, pane.width(), 38), center, title)
            if not paper.isEmpty():
                p.fillRect(paper.translated(0, 3).intersected(pane), QColor(0, 0, 0, 28))
            for side in ([i] if self.mode == 0 else ([0, 1] if self.mode == 1 else [1])):
                clip = QRectF(pane)
                if self.mode == 1:
                    cut = pane.left() + self.wipe * pane.width()
                    if side:
                        clip.setLeft(cut)
                    else:
                        clip.setRight(cut)
                p.save()
                p.setClipRect(clip)
                image = self.images[side]
                if image.isNull():
                    msg = self.tr("Save this page to preview the result.") if side else self.tr("Original unavailable")
                    p.setPen(ink)
                    p.drawText(clip.adjusted(10, 0, -10, 0), int(center) | int(Qt.TextFlag.TextWordWrap), msg)
                else:
                    p.drawImage(paper, image)
                    box = self._box(self.index, side, paper)
                    if box.isValid():
                        p.setPen(QPen(accent, 2))
                        p.drawRoundedRect(box, 6, 6)
                        label = f"{self.index + 1:02d}"
                        width = max(25, p.fontMetrics().horizontalAdvance(label) + 9)
                        badge = QRectF(min(pane.right(), box.right() + 5) - width,
                                       max(pane.top(), box.top() - 12), width, 23)
                        p.setBrush(accent)
                        p.drawRoundedRect(badge, 11, 11)
                        p.setPen(Qt.GlobalColor.white)
                        p.drawText(badge, center, label)
                p.restore()
            if self.mode == 1:
                p.setPen(QPen(accent, 2))
                p.drawLine(QPointF(cut, pane.top()), QPointF(cut, pane.bottom()))
                p.setBrush(accent)
                p.drawEllipse(QPointF(cut, pane.center().y()), 14, 14)
                p.setPen(Qt.GlobalColor.white)
                p.drawText(QRectF(cut - 14, pane.center().y() - 14, 28, 28), center, "↔")
        p.end()
        self.zoomChanged.emit(round(100 * self._paper(panes[0]).width() / max(1, self.source_size.width())))

    def scale_by(self, factor, at=None):
        pane = next((r for r in self._panes() if at is not None and r.contains(at)), self._panes()[0])
        offset = (at if at is not None else pane.center()) - pane.center()
        before = self._paper(pane).center() - pane.center()
        zoom = min(64., max(1., self.zoom * factor))
        self.pan = offset + (before - offset) * (zoom / self.zoom)
        self.zoom = zoom
        self.update()

    def wheelEvent(self, event):
        self.scale_by(1.18 ** (event.angleDelta().y() / 120), event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def _on_divider(self, point):
        pane = self._panes()[0]
        return self.mode == 1 and abs(point.x() - pane.left() - self.wipe * pane.width()) < 14

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            point = QPointF(event.pos())
            self.drag = (point, self._on_divider(point), self._paper(self._panes()[0]).center() - self._panes()[0].center())

    def mouseMoveEvent(self, event):
        point = QPointF(event.pos())
        self.setCursor(Qt.CursorShape.SplitHCursor if self._on_divider(point) else Qt.CursorShape.OpenHandCursor)
        if self.drag is not None:
            start, divider, pan = self.drag
            if divider:
                pane = self._panes()[0]
                self.wipe = min(.99, max(.01, (point.x() - pane.left()) / pane.width()))
            else:
                self.pan = pan + point - start
            self.update()

    def mouseReleaseEvent(self, event):
        point = QPointF(event.pos())
        drag, self.drag = self.drag, None
        if drag is None or drag[1] or (point - drag[0]).manhattanLength() > 4:
            return
        for i, pane in enumerate(self._panes()):
            if pane.contains(point):
                side = i if self.mode == 0 else int(self.mode == 2 or point.x() >= pane.left() + pane.width() * self.wipe)
                if self.images[side].isNull():
                    return
                paper = self._paper(pane)
                for idx in range(len(self.rows)):
                    if self._box(idx, side, paper).contains(point):
                        self.blockClicked.emit(idx)
                        return

    def keyPressEvent(self, event):
        if self.mode == 1 and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.wipe = max(.01, min(.99, self.wipe + (.05 if event.key() == Qt.Key.Key_Right else -.05)))
            self.update()
        else:
            super().keyPressEvent(event)
