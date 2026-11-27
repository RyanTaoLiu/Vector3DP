"""Preview the selected five-axis base band and support-loss domain."""
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout
from pyvistaqt import QtInteractor

from utils.multiAxisField import constraint_region_surface


def show_constraint_regions(parent, params, mesh):
    surface, base, outside, band = constraint_region_surface(mesh, params)
    support_active = params.objective == "combined" and params.support_weight > 0
    base_roles = []
    if params.base_alignment_weight > 0:
        base_roles.append("up alignment")
    if params.base_anchor_weight > 0:
        base_roles.append("scalar anchoring")
    if support_active:
        base_roles.append("support penalty" if params.support_on_base else "excluded from support penalty")
    if not base_roles:
        base_roles.append("base penalties off")

    dialog = QDialog(parent)
    dialog.setWindowTitle("Five-axis constraint regions")
    dialog.resize(900, 670)
    layout = QVBoxLayout(dialog)
    axis = params.up_axis.upper()
    note = QLabel(
        f"{band:g} mm above the platform along +{axis}. Triangle centres select the band.\n"
        f"Green base band · {len(base):,} faces · {', '.join(base_roles)}\n"
        f"Blue remaining surface · {len(outside):,} faces · "
        f"{'support penalty' if support_active else 'support penalty off'}",
        dialog,
    )
    note.setWordWrap(True)
    layout.addWidget(note)
    viewer = QtInteractor(dialog)
    layout.addWidget(viewer)
    buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    try:
        viewer.set_background("white")
        for faces, colour in ((outside, "#597cae"), (base, "#168458")):
            if len(faces):
                viewer.add_mesh(surface.extract_cells(faces), color=colour, show_scalar_bar=False)
        viewer.show_axes()
        viewer.view_isometric()
        dialog.exec_()
    finally:
        viewer.close()
        dialog.deleteLater()
