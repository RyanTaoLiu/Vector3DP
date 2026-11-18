"""Keep the existing light interface readable on dark desktop appearances.

Use Qt's cross-platform widget style and an explicit application palette before
constructing windows. Native desktop settings (fonts, DPI, file dialogs) remain
available; no operating-system appearance settings are changed.
"""
from pathlib import Path

from PyQt5.QtGui import QColor, QPalette


def apply_light_theme(app, base_stylesheet=""):
    """Apply a complete light palette, then the existing styles and contrast fixes."""
    # Clear stylesheet-derived palettes before choosing the standard palette.
    app.setStyleSheet("")
    app.setStyle("Fusion")
    palette = QPalette(app.style().standardPalette())
    colors = {
        QPalette.Window: "#f4f5f7",
        QPalette.WindowText: "#20242a",
        QPalette.Base: "#ffffff",
        QPalette.AlternateBase: "#edf0f4",
        QPalette.Text: "#20242a",
        QPalette.Button: "#edf0f4",
        QPalette.ButtonText: "#20242a",
        QPalette.ToolTipBase: "#fffbea",
        QPalette.ToolTipText: "#20242a",
        QPalette.Highlight: "#dce8f7",
        QPalette.HighlightedText: "#20242a",
        QPalette.BrightText: "#b42318",
        QPalette.Link: "#1759a6",
        QPalette.LinkVisited: "#6846a5",
        QPalette.Light: "#ffffff",
        QPalette.Midlight: "#e4e8ee",
        QPalette.Mid: "#b7bec8",
        QPalette.Dark: "#77818f",
        QPalette.Shadow: "#4a5360",
    }
    for group in (QPalette.Active, QPalette.Inactive, QPalette.Disabled):
        for role, color in colors.items():
            palette.setColor(group, role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor("#606975"))
    palette.setColor(QPalette.Disabled, QPalette.Base, QColor("#edf0f4"))
    app.setPalette(palette)

    # Resolve relative to this module, independent of launcher/current directory.
    stylesheet = Path(__file__).resolve().parents[2] / "resources/qss/LightContrast.qss"
    app.setStyleSheet(base_stylesheet + "\n" + stylesheet.read_text(encoding="utf-8"))
