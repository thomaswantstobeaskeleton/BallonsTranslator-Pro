# -*- coding: utf-8 -*-
"""Project chooser and recent work for the desktop editor."""
import os.path as osp

from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QFrame,
    QFileDialog,
    QSizePolicy,
    QPushButton,
)
from qtpy.QtCore import Qt, Signal, QTimer

from .custom_widget import Widget
from .custom_widget.helper import isDarkTheme


def _welcome_stylesheet(dark: bool) -> str:
    bg, panel, ink, muted, border, hover = (
        ("#232224", "#302e30", "#faf9f9", "#bdb9bc", "#494648", "#403e41") if dark else
        ("#efeeef", "#ffffff", "#242225", "#686468", "#dbd9db", "#f3eff0")
    )
    return f"""
        WelcomeWidget#WelcomeWidget {{ background: {bg}; }}
        WelcomeWidget QWidget#chooser {{ background: transparent; }}
        WelcomeWidget QFrame#WelcomeCard {{
            background: {panel}; border: 1px solid {border}; border-radius: 15px;
        }}
        WelcomeWidget QLabel {{ background: transparent; color: {ink}; }}
        WelcomeWidget QLabel#WelcomeTitle {{ font-size: 30px; font-weight: 600; }}
        WelcomeWidget QLabel#WelcomeCardTitle {{ font-size: 18px; font-weight: 600; }}
        WelcomeWidget QLabel#WelcomeRecentPlaceholder,
        WelcomeWidget QLabel#WelcomeSubtitle {{ color: {muted}; font-size: 15px; }}
        WelcomeWidget QScrollArea, WelcomeWidget QScrollArea QWidget {{ background: transparent; }}
        WelcomeWidget QPushButton {{
            background: {panel}; border: 1px solid {border}; border-radius: 8px;
            font-size: 15px; color: {ink}; padding: 5px 12px;
        }}
        WelcomeWidget QScrollArea QPushButton {{ text-align: left; border-color: transparent; }}
        WelcomeWidget QPushButton:hover {{ background: {hover}; }}
        WelcomeWidget QPushButton:focus {{ border: 1px solid #bf5268; }}
        WelcomeWidget QPushButton#primary {{ background: #981935; color: white; font-weight: 600; }}
        WelcomeWidget QPushButton#primary:hover {{ background: #b42345; }}
    """


class WelcomeCard(QFrame):
    """Group project actions or recent files."""
    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("WelcomeCard")
        # Styling is applied by parent WelcomeWidget via _welcome_stylesheet()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        if title:
            title_lbl = QLabel(title)
            title_lbl.setObjectName("WelcomeCardTitle")
            layout.addWidget(title_lbl)
        self._layout = layout

    def addWidget(self, w):
        self._layout.addWidget(w)

    def addLayout(self, l):
        self._layout.addLayout(l)

    def addStretch(self):
        self._layout.addStretch()


class WelcomeWidget(Widget):
    """First-start / welcome screen: open or create project, recent projects list."""
    open_folder_requested = Signal()
    open_project_requested = Signal(str)
    open_images_requested = Signal()
    open_acbf_requested = Signal()
    recent_project_clicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WelcomeWidget")
        self._recent_buttons = []
        self._build_ui()
        self._update_styles()

    def _update_styles(self):
        """Apply cohesive light/dark styles from current theme."""
        self.setStyleSheet(_welcome_stylesheet(isDarkTheme()))

    def showEvent(self, event):
        super().showEvent(event)
        # Defer stylesheet update to avoid QPainter conflicts with QGraphicsOpacityEffect
        # during the show/paint cycle (fixes "paint device can only be painted by one painter" spam).
        QTimer.singleShot(0, self._update_styles)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(20, 16, 20, 16)
        chooser = QWidget()
        chooser.setObjectName("chooser")
        chooser.setFixedWidth(790)
        chooser.setMaximumHeight(455)
        layout.addWidget(chooser)
        layout = QVBoxLayout(chooser)
        layout.setSpacing(10)

        # Title
        title = QLabel(self.tr("BallonsTranslator Pro"))
        title.setObjectName("WelcomeTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel(self.tr("Open a chapter folder to translate its pages, or resume a project."))
        subtitle.setObjectName("WelcomeSubtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle)

        layout.addSpacing(12)

        # Primary actions card
        actions_card = WelcomeCard(parent=self)
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        self._btn_open_folder = QPushButton(self.tr("Open folder…"))
        self._btn_open_folder.setToolTip(self.tr("Open a folder containing images (creates or loads project)."))
        self._btn_open_folder.setObjectName("primary")
        self._btn_open_folder.setMinimumHeight(40)
        self._btn_open_folder.setMinimumWidth(160)
        self._btn_open_folder.clicked.connect(self._on_open_folder)
        btn_layout.addWidget(self._btn_open_folder)

        self._btn_open_project = QPushButton(self.tr("Open project…"))
        self._btn_open_project.setToolTip(self.tr("Open an existing project (.json)."))
        self._btn_open_project.setMinimumHeight(40)
        self._btn_open_project.setMinimumWidth(160)
        self._btn_open_project.clicked.connect(self._on_open_project)
        btn_layout.addWidget(self._btn_open_project)

        self._btn_open_images = QPushButton(self.tr("Open images…"))
        self._btn_open_images.setToolTip(self.tr("Select image files to open as a new project."))
        self._btn_open_images.setMinimumHeight(40)
        self._btn_open_images.setMinimumWidth(140)
        self._btn_open_images.clicked.connect(self.open_images_requested.emit)
        btn_layout.addWidget(self._btn_open_images)

        self._btn_open_acbf = QPushButton(self.tr("Open archive…"))
        self._btn_open_acbf.setToolTip(self.tr("Open a comic archive (.cbz/.zip)."))
        self._btn_open_acbf.setMinimumHeight(40)
        self._btn_open_acbf.setMinimumWidth(140)
        self._btn_open_acbf.clicked.connect(self.open_acbf_requested.emit)
        btn_layout.addWidget(self._btn_open_acbf)


        actions_card.addLayout(btn_layout)
        layout.addWidget(actions_card)

        # Recent projects card
        self._recent_card = WelcomeCard(self.tr("Recent projects"), self)
        self._recent_scroll = QScrollArea()
        self._recent_scroll.setWidgetResizable(True)
        self._recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._recent_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._recent_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._recent_inner = QWidget()
        self._recent_inner_layout = QVBoxLayout(self._recent_inner)
        self._recent_inner_layout.setContentsMargins(0, 0, 8, 0)
        self._recent_inner_layout.setSpacing(6)
        self._recent_placeholder = QLabel(self.tr("Projects you open will appear here."))
        self._recent_placeholder.setObjectName("WelcomeRecentPlaceholder")
        self._recent_inner_layout.addWidget(self._recent_placeholder)
        self._recent_inner_layout.addStretch()
        self._recent_scroll.setWidget(self._recent_inner)
        self._recent_card.addWidget(self._recent_scroll)
        self._recent_scroll.setMinimumHeight(120)
        self._recent_scroll.setMaximumHeight(220)
        layout.addWidget(self._recent_card)

        layout.addStretch()

    def _on_open_folder(self):
        self.open_folder_requested.emit()

    def _on_open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Open project"),
            "",
            self.tr("Project files (*.json);;All files (*)"),
        )
        if path and osp.isfile(path):
            self.open_project_requested.emit(path)

    def set_recent_projects(self, paths: list):
        """Update the list of recent project paths (full directory or .json paths)."""
        for btn in self._recent_buttons:
            self._recent_inner_layout.removeWidget(btn)
            btn.hide()
            btn.deleteLater()
        self._recent_buttons.clear()

        for p in paths:
            if not p or not osp.exists(p):
                continue
            display = osp.basename(osp.dirname(p)) if p.endswith(".json") else osp.basename(p)
            if not display:
                display = p
            directory = osp.dirname(osp.normpath(p))
            label = f"{display}    {directory}"
            btn = QPushButton(self.fontMetrics().elidedText(label, Qt.TextElideMode.ElideMiddle, 650).replace("&", "&&"))
            btn.setToolTip(p)
            btn.setMinimumHeight(36)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda checked=False, path=p: self.recent_project_clicked.emit(path))
            self._recent_inner_layout.insertWidget(self._recent_inner_layout.count() - 1, btn)
            self._recent_buttons.append(btn)
        self._recent_placeholder.setVisible(not self._recent_buttons)
