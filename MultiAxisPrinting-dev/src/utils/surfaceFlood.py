"""Grow a surface patch across shared edges, stopping at sharp dihedral angles."""
from __future__ import annotations

import numpy as np


class SurfaceFloodGraph:
    def __init__(self, points, triangles):
        points = np.asarray(points, dtype=float)
        self.triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        face_points = points[self.triangles]
        normals = np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        self.valid = np.isfinite(lengths) & (lengths > 0.0)
        normals[self.valid] /= lengths[self.valid, None]
        self.neighbors = [[] for _ in self.triangles]
        edge_faces = {}
        for face_id in np.flatnonzero(self.valid):
            a, b, c = self.triangles[face_id]
            for edge in ((a, b), (b, c), (c, a)):
                edge_faces.setdefault(tuple(sorted(edge)), []).append(int(face_id))
        for owners in edge_faces.values():
            # Boundaries and nonmanifold edges are barriers.
            if len(owners) != 2:
                continue
            left, right = owners
            cosine = float(np.clip(np.dot(normals[left], normals[right]), -1.0, 1.0))
            self.neighbors[left].append((right, cosine))
            self.neighbors[right].append((left, cosine))

    def region_vertices(self, seed_face: int, angle_degrees: float):
        if not np.isfinite(angle_degrees) or not 0.0 <= angle_degrees <= 180.0:
            raise ValueError("Flood break angle must be between 0 and 180 degrees.")
        if not 0 <= seed_face < len(self.triangles) or not self.valid[seed_face]:
            return np.empty(0, dtype=np.int64)
        minimum_cosine = float(np.cos(np.radians(angle_degrees)))
        visited = {seed_face}
        pending = [seed_face]
        while pending:
            current = pending.pop()
            for neighbor, cosine in self.neighbors[current]:
                if neighbor not in visited and cosine >= minimum_cosine - 1e-12:
                    visited.add(neighbor)
                    pending.append(neighbor)
        return np.unique(self.triangles[list(visited)].reshape(-1))
