from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt5.QtWidgets import QWidget
    import pyvista as pv


def _resolve_mesh_and_title(mesh_or_item, title: str | None):
    if hasattr(mesh_or_item, "pv_mesh"):
        mesh = mesh_or_item.pv_mesh
        mesh_name = getattr(mesh_or_item, "mesh_name", "mesh")
        default_title = f"Select Mesh Points - {mesh_name}"
    else:
        mesh = mesh_or_item
        default_title = "Select Mesh Points"
    return mesh, (title or default_title)


def _run_point_selection_dialog(mesh_or_item, parent: "QWidget | None" = None, title: str | None = None):
    from PyQt5.QtWidgets import QApplication

    from components.meshView.pointSelectionDialog import PointSelectionDialog

    mesh, dialog_title = _resolve_mesh_and_title(mesh_or_item, title)
    if parent is None:
        parent = QApplication.activeWindow()

    dialog = PointSelectionDialog(mesh, parent=parent, title=dialog_title)
    accepted = dialog.exec_()
    if not accepted:
        return None

    return {
        "selected_ids": dialog.get_selected_ids(),
        "load_ids": dialog.get_load_ids(),
        "fix_ids": dialog.get_fix_ids(),
        "load_direction": dialog.get_load_direction(),
    }


def select_mesh_point_ids(mesh_or_item, parent: "QWidget | None" = None, title: str | None = None) -> list[int] | None:
    dialog_result = _run_point_selection_dialog(mesh_or_item, parent=parent, title=title)
    if dialog_result is None:
        return None
    return dialog_result["selected_ids"]


def _build_role_point_cloud(mesh, point_ids, role_name: str, load_direction):
    import numpy as np
    import pyvista as pv

    point_ids = list(point_ids)
    selection_order = np.arange(len(point_ids), dtype=np.int64)
    if point_ids:
        selected_points = pv.PolyData(mesh.points[point_ids])
    else:
        selected_points = pv.PolyData(np.empty((0, 3)))

    role_code = {"selected": 0, "fix": 1, "load": 2}[role_name]
    selected_points.field_data["original_point_ids"] = np.asarray(point_ids, dtype=np.int64)
    selected_points.field_data["selection_order"] = selection_order
    selected_points.field_data["load_direction"] = load_direction[None, :]
    selected_points.field_data["boundary_role_code"] = np.asarray([role_code], dtype=np.int8)
    return selected_points


def build_point_selection_result(
    mesh,
    selected_ids,
    selection_field_name: str = "selected_points",
    load_direction=None,
) -> dict:
    return build_boundary_condition_result(
        mesh,
        load_ids=selected_ids,
        fix_ids=[],
        selected_field_name=selection_field_name,
        load_direction=load_direction,
    )


def build_boundary_condition_result(
    mesh,
    load_ids,
    fix_ids,
    selected_field_name: str = "selected_points",
    fixed_field_name: str = "fix_mask",
    load_field_name: str = "load_mask",
    load_direction=None,
) -> dict:
    import numpy as np

    marked_mesh = mesh.copy(deep=True)
    load_ids = list(dict.fromkeys(int(point_id) for point_id in load_ids))
    fix_ids = list(dict.fromkeys(int(point_id) for point_id in fix_ids))
    if load_direction is None:
        load_direction = np.array([0.0, 0.0, -1.0], dtype=float)
    load_direction = np.asarray(load_direction, dtype=float).reshape(-1)
    if load_direction.size != 3:
        raise ValueError(f"load_direction must have 3 components, got shape {load_direction.shape}.")

    overlap = set(load_ids) & set(fix_ids)
    if overlap:
        raise ValueError(f"load_ids and fix_ids must be disjoint, got overlap {sorted(overlap)}.")

    selected_ids = list(dict.fromkeys(load_ids + fix_ids))
    selected_mask = np.zeros(marked_mesh.n_points, dtype=np.uint8)
    load_mask = np.zeros(marked_mesh.n_points, dtype=np.uint8)
    fix_mask = np.zeros(marked_mesh.n_points, dtype=np.uint8)
    boundary_role = np.zeros(marked_mesh.n_points, dtype=np.uint8)
    if selected_ids:
        selected_mask[selected_ids] = 1
    if load_ids:
        load_mask[load_ids] = 1
        boundary_role[load_ids] = 2
    if fix_ids:
        fix_mask[fix_ids] = 1
        boundary_role[fix_ids] = 1

    marked_mesh.point_data[selected_field_name] = selected_mask
    marked_mesh.point_data[fixed_field_name] = fix_mask
    marked_mesh.point_data[load_field_name] = load_mask
    marked_mesh.point_data["boundary_condition_role"] = boundary_role
    marked_mesh.point_data["is_boundary_condition"] = selected_mask
    marked_mesh.set_active_scalars(selected_field_name)
    marked_mesh.field_data[f"{selected_field_name}_ids"] = np.asarray(selected_ids, dtype=np.int64)
    marked_mesh.field_data[f"{selected_field_name}_count"] = np.asarray([len(selected_ids)], dtype=np.int64)
    marked_mesh.field_data[f"{fixed_field_name}_ids"] = np.asarray(fix_ids, dtype=np.int64)
    marked_mesh.field_data[f"{fixed_field_name}_count"] = np.asarray([len(fix_ids)], dtype=np.int64)
    marked_mesh.field_data[f"{load_field_name}_ids"] = np.asarray(load_ids, dtype=np.int64)
    marked_mesh.field_data[f"{load_field_name}_count"] = np.asarray([len(load_ids)], dtype=np.int64)
    marked_mesh.field_data["load_direction"] = load_direction[None, :]
    return {"boundary_conditions": marked_mesh}


def select_mesh_points(
    mesh_or_item,
    parent: "QWidget | None" = None,
    title: str | None = None,
    selection_field_name: str = "selected_points",
) -> dict | None:
    return select_fea_boundary_conditions(
        mesh_or_item,
        parent=parent,
        title=title,
        selected_field_name=selection_field_name,
    )


def select_fea_boundary_conditions(
    mesh_or_item,
    parent: "QWidget | None" = None,
    title: str | None = None,
    selected_field_name: str = "selected_points",
    fixed_field_name: str = "fix_mask",
    load_field_name: str = "load_mask",
) -> dict | None:
    mesh, _ = _resolve_mesh_and_title(mesh_or_item, title)
    dialog_result = _run_point_selection_dialog(mesh_or_item, parent=parent, title=title)
    if dialog_result is None:
        return None
    return build_boundary_condition_result(
        mesh,
        load_ids=dialog_result["load_ids"],
        fix_ids=dialog_result["fix_ids"],
        selected_field_name=selected_field_name,
        fixed_field_name=fixed_field_name,
        load_field_name=load_field_name,
        load_direction=dialog_result["load_direction"],
    )
