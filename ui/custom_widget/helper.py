from qtpy.QtGui import QColor

from utils.config import pcfg


def isDarkTheme():
    return pcfg.darkmode

def themeColor():
    return QColor(247, 142, 165, 210) if isDarkTheme() else QColor(152, 25, 53, 200)