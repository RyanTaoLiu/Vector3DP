"""Conservative fixed-axis travel for the MAP exporter.

Neelotpal Dutta; additional author details: ______________________________.
Extrusion strands are never reversed or joined. Raster cells contain upper
bounds, so their resolution affects conservatism rather than collision misses.
"""
import json
import math
from pathlib import Path
import numpy as np


def patch_provenance(items, scalar, saved_jobs=None):
    """Recover saved patch identity; do not guess scalar order from names."""
    cache = {}
    result = []
    for _, mesh in items:
        path = scalar(mesh, 'source_path', '')
        row = None
        if path:
            path = Path(json.loads(path) if str(path).startswith('"') else path)
            folder = path.parent.resolve()
            if folder not in cache:
                meta = folder/'batch_3axis.meta.json'
                data = (saved_jobs or {}).get(folder)
                if data is None:
                    data = json.loads(meta.read_text(encoding='utf8')) if meta.is_file() else {}
                cache[folder] = {r.get('output_path_file'): r for r in data.get('layers', [])}
            row = cache[folder].get(path.name)
        if row is None and scalar(mesh, 'layer_scalar') is not None:
            row = dict(scalar=scalar(mesh, 'layer_scalar'), part=scalar(mesh, 'part'),
                       layer_main=scalar(mesh, 'layer_main'),
                       is_planar_base_layer=scalar(mesh, 'is_planar_base_layer', False))
        result.append(row)
    return result


class PrintedEnvelope:
    """Conservative raster of bead segment boxes in machine XY (top Z).

    All cells touched by each segment's expanded AABB are updated. The head
    sweep is enclosed by an XY rectangle, including both travel endpoints.
    This certifies separation of the supplied box and bead enclosures only;
    it does not represent delta arms or an unspecified nozzle/shaft shape.
    """
    def __init__(self, low, high, cell=1., flow_enclosure=1.):
        self.low = np.asarray(low, float)[:2]-cell
        self.cell = cell
        self.flow_enclosure = flow_enclosure
        self.shape = np.ceil((np.asarray(high)[:2]-self.low)/cell).astype(int)+2
        self.top = np.full(tuple(self.shape), -np.inf)

    def indices(self, low, high):
        a = np.floor((np.asarray(low)-self.low)/self.cell).astype(int)
        b = np.floor((np.asarray(high)-self.low)/self.cell).astype(int)
        return np.maximum(a, 0), np.minimum(b, self.shape-1)

    def add(self, xyz, widths, heights):
        # Spherical enclosures deliberately overestimate the bead top.
        r = heights + self.flow_enclosure*widths/2
        radius = np.maximum(r[:-1], r[1:])
        a, b = xyz[:-1], xyz[1:]
        lo = np.minimum(a[:,:2], b[:,:2])-radius[:,None]
        hi = np.maximum(a[:,:2], b[:,:2])+radius[:,None]
        iz = np.maximum(a[:,2], b[:,2])+radius
        ia = np.maximum(np.floor((lo-self.low)/self.cell).astype(int), 0)
        ib = np.minimum(np.floor((hi-self.low)/self.cell).astype(int), self.shape-1)
        span = ib-ia
        for x in range(int(span[:,0].max())+1):
            for y in range(int(span[:,1].max())+1):
                mask = (span[:,0]>=x)&(span[:,1]>=y)
                np.maximum.at(self.top, (ia[mask,0]+x, ia[mask,1]+y), iz[mask])

    def maximum(self, low, high):
        a,b = self.indices(low,high)
        if np.any(b<a): return -math.inf
        return float(self.top[a[0]:b[0]+1,a[1]:b[1]+1].max())

    def transfer_height(self, start, end, tool_lower, tool_upper, clearance):
        # Narrow nozzle column plus the complete supplied head-box footprint.
        lo,hi = np.minimum(start[:2],end[:2]), np.maximum(start[:2],end[:2])
        tip = self.maximum(lo-clearance, hi+clearance)
        head = self.maximum(lo+tool_lower[:2], hi+tool_upper[:2])
        return max(start[2], end[2], tip+clearance, head-tool_lower[2]+clearance)

    def direct_transfer_clear(self, start, end, tool_lower, tool_upper, clearance):
        """Bound the entire head sweep for a short, unlifted straight move.

        The nozzle tip follows the short gap without a lift, as during normal
        slicing travel. Only the supplied elevated head box is checked here.
        """
        lo, hi = np.minimum(start[:2], end[:2]), np.maximum(start[:2], end[:2])
        head = self.maximum(lo+tool_lower[:2], hi+tool_upper[:2])
        return min(start[2], end[2])+tool_lower[2] >= head+clearance


def fixed_tool_box(path):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if not np.allclose(data.get('build_direction', []), [0,0,1]):
        raise ValueError('Short-transfer tool JSON must use host Z-up build_direction.')
    if not np.allclose(data.get('in_plane_u', [1,0,0]), [1,0,0]):
        raise ValueError('Short-transfer tool JSON must use host +X in_plane_u.')
    # Existing 3-axis tool JSON: local Y is axial, local Z is in-plane.
    lower = np.array([data['tool_'+a+'_min'] for a in 'xzy'],float)
    upper = np.array([data['tool_'+a+'_max'] for a in 'xzy'],float)
    # v = cross(u, n) = -host Y for host +X / +Z. Preserve asymmetric boxes.
    lower[1], upper[1] = -upper[1], -lower[1]
    if not np.isfinite([lower,upper]).all() or np.any(upper<=lower) or lower[2]<0:
        raise ValueError('Invalid fixed-axis travel tool box.')
    return lower,upper
