"""Preserve planner roles on extrusion cells, independently of display/file order."""
from functools import lru_cache
from pathlib import Path
import numpy as np


def point_roles(folder, layer, count):
    """Read contiguous half-open point-index tag blocks from the saved planner."""
    name = layer.get('path_tag_file')
    if not name:
        return None
    path = Path(folder)/name
    blocks = []
    previous = 0
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) != 3:
            raise ValueError('Invalid path-role block: '+str(path))
        start, end = int(fields[0]), int(fields[1])
        role = fields[2].strip()
        if start != previous or end <= start or end > count or not role or len(role) > 120 or any(ord(c) < 32 for c in role):
            raise ValueError('Path-role ranges must cover the original point indices without gaps or overlaps: '+str(path))
        blocks.append((start, end, role)); previous = end
    if not blocks or previous != count:
        raise ValueError('Path-role ranges do not cover every saved path point: '+str(path))
    roles = np.empty(count, dtype='<U'+str(max(len(row[2]) for row in blocks)))
    for start, end, role in blocks:
        roles[start:end] = role
    return roles


def field(mesh, key, default=None):
    values = mesh.field_data.get(key)
    return values[0].item() if values is not None and len(values) and hasattr(values[0], 'item') else values[0] if values is not None and len(values) else default


def cell_values(mesh, key, default, integer=False):
    values = mesh.cell_data.get(key)
    if values is None:
        values = np.full(mesh.n_cells, field(mesh, key, default))
    values = np.asarray(values).reshape(-1)
    if len(values) != mesh.n_cells:
        raise ValueError('Toolpath '+key+' does not match the line-cell indices.')
    if integer:
        numeric = np.asarray(values, dtype=float)
        if not np.isfinite(numeric).all() or np.any(numeric != np.floor(numeric)):
            raise ValueError('Invalid stored toolpath '+key+'.')
        return numeric.astype(np.int64)
    strings = np.asarray(values, dtype=str)
    if any(not value or len(value) > 120 or any(ord(c) < 32 for c in value) for value in strings):
        raise ValueError('Invalid stored toolpath '+key+'.')
    return strings


@lru_cache(maxsize=512)
def family(role, part='unknown', layer_role='unknown'):
    role = role.strip().lower().replace(' ', '_')
    part, layer_role = part.lower(), layer_role.lower()
    if role.startswith(('support_contact', 'support_interface')) or layer_role in ('support_contact', 'support_interface'):
        return 'support_interface'
    if role.startswith('support_platform') or layer_role == 'support_platform':
        return 'platform'
    if role.startswith('support_') or part == 'support':
        return 'support_infill' if any(word in role for word in ('infill', 'hatch', 'repair', 'raster')) else 'support'
    if role in ('boundary_loop', 'wall', 'outer_wall', 'inner_wall', 'perimeter', 'contour', 'model_boundary'):
        return 'wall'
    if role in ('inner_raster', 'sparse_infill', 'infill', 'model_infill', 'base_layer'):
        return 'infill'
    if role in ('top_layer', 'top_surface', 'top_boundary_loop', 'top_inner_raster', 'ironing'):
        return 'top_surface'
    return 'default'


def metadata(mesh):
    return dict(roles=cell_values(mesh, 'path_role', 'unknown'),
                main=cell_values(mesh, 'layer_main', -1, True),
                sub=cell_values(mesh, 'layer_sub', -1, True),
                first=cell_values(mesh, 'job_first_layer_main', -1, True),
                part=str(field(mesh, 'part', 'unknown')), layer_role=str(field(mesh, 'layer_role', 'unknown')))
