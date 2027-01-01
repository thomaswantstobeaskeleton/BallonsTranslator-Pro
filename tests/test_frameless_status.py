"""Regression coverage for frameless GUI builds without QMainWindow.statusBar."""
import ast
from pathlib import Path

from ui.mainwindow import MainWindow
from ui.pipeline_insights_widget import PipelineInsightsWidget


def test_status_reaches_insights_without_a_status_bar():
    panel = PipelineInsightsWidget()
    MainWindow._show_status_message(_Window(panel), "No pages left")
    assert "No pages left" in panel.event_list.item(0).text()


class _Window:
    def __init__(self, panel):
        self.pipelineInsightsPanel = panel


def test_main_window_does_not_require_a_qmainwindow():
    source = Path(__file__).parents[1] / "ui" / "mainwindow.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    direct = [node.lineno for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "statusBar" and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "self"]
    assert not direct, f"Use _show_status_message in frameless builds at lines {direct}"
