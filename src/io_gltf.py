"""GLB/glTF IO utilities for loading and saving meshes with morph targets.

This module provides robust GLB loading/saving functionality with proper handling
of morph targets (shape keys) while preserving vertex order and topology.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

try:
    from pygltflib import GLTF2, Accessor, BufferView, Primitive, Mesh as GltfMesh
    HAS_PYGLTFLIB = True
except ImportError:
    HAS_PYGLTFLIB = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


@dataclass
class MeshData:
    """Container for mesh data extracted from GLB file.

    Attributes:
        vertices: Neutral pose vertices, shape (N, 3), float32
        faces: Triangle indices, shape (F, 3), int32
        morph_deltas: Morph target deltas, shape (K, N, 3), float32
        morph_names: List of morph target names, length K
        normals: Optional vertex normals, shape (N, 3), float32
        uvs: Optional UV coordinates, shape (N, 2), float32
    """
    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (F, 3) int32
    morph_deltas: np.ndarray  # (K, N, 3) float32
    morph_names: List[str]
    normals: Optional[np.ndarray] = None  # (N, 3) float32
    uvs: Optional[np.ndarray] = None  # (N, 2) float32

    def __post_init__(self):
        """Validate shapes after initialization."""
        n_verts = self.vertices.shape[0]
        if self.morph_deltas.shape[0] > 0:
            assert self.morph_deltas.shape[1] == n_verts, (
                f"Morph deltas vertex count {self.morph_deltas.shape[1]} != mesh vertex count {n_verts}"
            )
            assert len(self.morph_names) == self.morph_deltas.shape[0], (
                f"Morph names count {len(self.morph_names)} != morph deltas count {self.morph_deltas.shape[0]}"
            )

    @property
    def n_vertices(self) -> int:
        return self.vertices.shape[0]

    @property
    def n_faces(self) -> int:
        return self.faces.shape[0]

    @property
    def n_morphs(self) -> int:
        return self.morph_deltas.shape[0]

    def get_edges(self) -> np.ndarray:
        """Extract unique edges from faces.

        Returns:
            edges: (E, 2) array of vertex indices for each edge
        """
        edges = set()
        for f in self.faces:
            for i in range(3):
                e = tuple(sorted([f[i], f[(i + 1) % 3]]))
                edges.add(e)
        return np.array(list(edges), dtype=np.int32)

    def get_adjacency_list(self) -> List[List[int]]:
        """Build adjacency list from faces.

        Returns:
            adjacency: List of neighbor vertex indices for each vertex
        """
        adjacency = [[] for _ in range(self.n_vertices)]
        for f in self.faces:
            for i in range(3):
                v0, v1 = f[i], f[(i + 1) % 3]
                if v1 not in adjacency[v0]:
                    adjacency[v0].append(v1)
                if v0 not in adjacency[v1]:
                    adjacency[v1].append(v0)
        return adjacency


def load_shape_names(path: Union[str, Path]) -> List[str]:
    """Load shape key names from a text file (one name per line).

    Args:
        path: Path to text file containing shape names

    Returns:
        List of shape names
    """
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        names = [line.strip() for line in f if line.strip()]
    return names


def _read_accessor_data(gltf: GLTF2, accessor_index: int) -> np.ndarray:
    """Read data from a glTF accessor.

    Args:
        gltf: GLTF2 object
        accessor_index: Index of the accessor

    Returns:
        NumPy array with the accessor data
    """
    accessor = gltf.accessors[accessor_index]
    buffer_view = gltf.bufferViews[accessor.bufferView]

    # Get binary data
    binary_blob = gltf.binary_blob()

    # Calculate byte offsets
    byte_offset = (buffer_view.byteOffset or 0) + (accessor.byteOffset or 0)

    # Determine dtype
    component_type_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dtype = component_type_map[accessor.componentType]

    # Determine number of components
    type_size_map = {
        'SCALAR': 1,
        'VEC2': 2,
        'VEC3': 3,
        'VEC4': 4,
        'MAT2': 4,
        'MAT3': 9,
        'MAT4': 16,
    }
    n_components = type_size_map[accessor.type]

    # Calculate total elements
    n_elements = accessor.count * n_components
    byte_length = n_elements * np.dtype(dtype).itemsize

    # Read data
    data = np.frombuffer(
        binary_blob[byte_offset:byte_offset + byte_length],
        dtype=dtype
    ).copy()

    # Reshape if needed
    if n_components > 1:
        data = data.reshape(accessor.count, n_components)

    return data


def load_glb(
    path: Union[str, Path],
    shape_names_path: Optional[Union[str, Path]] = None,
) -> MeshData:
    """Load a GLB file and extract mesh data with morph targets.

    Args:
        path: Path to the GLB file
        shape_names_path: Optional path to text file with morph target names.
            If not provided, names are extracted from glTF extras or generated.

    Returns:
        MeshData object containing vertices, faces, morph deltas, and names

    Raises:
        ValueError: If the GLB file is invalid or has no mesh
        ImportError: If pygltflib is not installed
    """
    if not HAS_PYGLTFLIB:
        raise ImportError("pygltflib is required for GLB loading. Install with: pip install pygltflib")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GLB file not found: {path}")

    # Load GLB
    gltf = GLTF2().load(str(path))

    if not gltf.meshes:
        raise ValueError(f"No meshes found in GLB file: {path}")

    # Get first mesh
    mesh = gltf.meshes[0]

    if not mesh.primitives:
        raise ValueError(f"No primitives found in mesh: {path}")

    primitive = mesh.primitives[0]

    # Extract vertices (POSITION)
    if primitive.attributes.POSITION is None:
        raise ValueError("Mesh has no POSITION attribute")

    vertices = _read_accessor_data(gltf, primitive.attributes.POSITION).astype(np.float32)

    # Extract faces/indices
    if primitive.indices is not None:
        faces = _read_accessor_data(gltf, primitive.indices).astype(np.int32)
        faces = faces.reshape(-1, 3)
    else:
        # Generate implicit triangle indices
        n_verts = vertices.shape[0]
        faces = np.arange(n_verts, dtype=np.int32).reshape(-1, 3)

    # Extract normals (optional)
    normals = None
    if primitive.attributes.NORMAL is not None:
        normals = _read_accessor_data(gltf, primitive.attributes.NORMAL).astype(np.float32)

    # Extract UVs (optional)
    uvs = None
    if primitive.attributes.TEXCOORD_0 is not None:
        uvs = _read_accessor_data(gltf, primitive.attributes.TEXCOORD_0).astype(np.float32)

    # Extract morph targets
    morph_deltas = []
    if primitive.targets:
        for target in primitive.targets:
            if target.get('POSITION') is not None:
                delta = _read_accessor_data(gltf, target['POSITION']).astype(np.float32)
                morph_deltas.append(delta)
            else:
                # No position delta for this target, use zeros
                morph_deltas.append(np.zeros_like(vertices))

    if morph_deltas:
        morph_deltas = np.stack(morph_deltas, axis=0)
    else:
        morph_deltas = np.zeros((0, vertices.shape[0], 3), dtype=np.float32)

    # Get morph target names
    morph_names = []
    n_morphs = morph_deltas.shape[0]

    # Try to get names from mesh extras
    if mesh.extras and isinstance(mesh.extras, dict):
        if 'targetNames' in mesh.extras:
            morph_names = mesh.extras['targetNames']

    # Try from glTF extensions (KHR_mesh_quantization or other)
    if not morph_names and hasattr(mesh, 'extensions') and mesh.extensions:
        # Some exporters put target names in extensions
        pass

    # Load from sidecar file if provided
    if shape_names_path:
        morph_names = load_shape_names(shape_names_path)

    # Generate default names if needed
    if len(morph_names) < n_morphs:
        for i in range(len(morph_names), n_morphs):
            morph_names.append(f"shapekey_{i}")

    # Truncate if too many names
    morph_names = morph_names[:n_morphs]

    return MeshData(
        vertices=vertices,
        faces=faces,
        morph_deltas=morph_deltas,
        morph_names=morph_names,
        normals=normals,
        uvs=uvs,
    )


def save_glb(
    path: Union[str, Path],
    mesh_data: MeshData,
    template_path: Optional[Union[str, Path]] = None,
) -> None:
    """Save mesh data with morph targets to a GLB file.

    Args:
        path: Output path for the GLB file
        mesh_data: MeshData object containing vertices, faces, and morph targets
        template_path: Optional template GLB to copy materials/textures from

    Raises:
        ImportError: If pygltflib is not installed
    """
    if not HAS_PYGLTFLIB:
        raise ImportError("pygltflib is required for GLB saving. Install with: pip install pygltflib")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Build binary buffer
    buffer_data = bytearray()
    accessors = []
    buffer_views = []

    def add_accessor(data: np.ndarray, component_type: int, accessor_type: str) -> int:
        """Add data to buffer and create accessor."""
        nonlocal buffer_data

        # Ensure data is contiguous and correct dtype
        data = np.ascontiguousarray(data)

        # Align to 4 bytes
        while len(buffer_data) % 4 != 0:
            buffer_data.append(0)

        byte_offset = len(buffer_data)
        data_bytes = data.tobytes()
        buffer_data.extend(data_bytes)

        # Create buffer view
        bv_index = len(buffer_views)
        buffer_views.append(BufferView(
            buffer=0,
            byteOffset=byte_offset,
            byteLength=len(data_bytes),
        ))

        # Create accessor
        acc_index = len(accessors)

        # Calculate min/max for POSITION data
        min_vals = None
        max_vals = None
        if accessor_type in ('VEC3', 'VEC2'):
            if len(data.shape) == 2:
                min_vals = data.min(axis=0).tolist()
                max_vals = data.max(axis=0).tolist()

        accessors.append(Accessor(
            bufferView=bv_index,
            byteOffset=0,
            componentType=component_type,
            count=data.shape[0],
            type=accessor_type,
            min=min_vals,
            max=max_vals,
        ))

        return acc_index

    # Add vertex positions
    pos_accessor = add_accessor(
        mesh_data.vertices.astype(np.float32),
        5126,  # FLOAT
        'VEC3'
    )

    # Add indices
    indices_flat = mesh_data.faces.flatten().astype(np.uint32)
    indices_accessor = add_accessor(
        indices_flat,
        5125,  # UNSIGNED_INT
        'SCALAR'
    )

    # Add normals if present
    normal_accessor = None
    if mesh_data.normals is not None:
        normal_accessor = add_accessor(
            mesh_data.normals.astype(np.float32),
            5126,
            'VEC3'
        )

    # Add UVs if present
    uv_accessor = None
    if mesh_data.uvs is not None:
        uv_accessor = add_accessor(
            mesh_data.uvs.astype(np.float32),
            5126,
            'VEC2'
        )

    # Add morph targets
    morph_targets = []
    for i in range(mesh_data.n_morphs):
        delta = mesh_data.morph_deltas[i].astype(np.float32)
        delta_accessor = add_accessor(delta, 5126, 'VEC3')
        morph_targets.append({'POSITION': delta_accessor})

    # Build primitive attributes
    attributes = type('Attributes', (), {
        'POSITION': pos_accessor,
        'NORMAL': normal_accessor,
        'TEXCOORD_0': uv_accessor,
    })()

    # Create primitive
    primitive = Primitive(
        attributes=attributes,
        indices=indices_accessor,
        targets=morph_targets if morph_targets else None,
    )

    # Create mesh with extras for target names
    mesh_extras = None
    if mesh_data.morph_names:
        mesh_extras = {'targetNames': mesh_data.morph_names}

    mesh = GltfMesh(
        primitives=[primitive],
        extras=mesh_extras,
        weights=[0.0] * mesh_data.n_morphs if mesh_data.n_morphs > 0 else None,
    )

    # Create GLTF structure
    from pygltflib import Buffer, Node, Scene, Asset

    gltf = GLTF2(
        asset=Asset(version="2.0", generator="face-shapekey-transfer"),
        scenes=[Scene(nodes=[0])],
        nodes=[Node(mesh=0)],
        meshes=[mesh],
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[Buffer(byteLength=len(buffer_data))],
    )

    # Set binary blob
    gltf.set_binary_blob(bytes(buffer_data))

    # Save GLB
    gltf.save(str(path))


def verify_topology_match(mesh1: MeshData, mesh2: MeshData) -> Tuple[bool, str]:
    """Verify that two meshes have matching topology.

    Args:
        mesh1: First mesh
        mesh2: Second mesh

    Returns:
        (match, message) tuple indicating if topologies match and any differences
    """
    issues = []

    # Check vertex count
    if mesh1.n_vertices != mesh2.n_vertices:
        issues.append(f"Vertex count mismatch: {mesh1.n_vertices} vs {mesh2.n_vertices}")

    # Check face count
    if mesh1.n_faces != mesh2.n_faces:
        issues.append(f"Face count mismatch: {mesh1.n_faces} vs {mesh2.n_faces}")

    # Check face indices match
    if mesh1.n_faces == mesh2.n_faces:
        if not np.array_equal(mesh1.faces, mesh2.faces):
            n_diff = np.sum(mesh1.faces != mesh2.faces)
            issues.append(f"Face indices differ at {n_diff} positions")

    if issues:
        return False, "; ".join(issues)

    return True, "Topologies match"


def load_glb_trimesh(path: Union[str, Path]) -> MeshData:
    """Alternative GLB loader using trimesh (backup option).

    Note: trimesh may not preserve morph targets as well as pygltflib.

    Args:
        path: Path to GLB file

    Returns:
        MeshData with basic mesh data (may not include morph targets)
    """
    if not HAS_TRIMESH:
        raise ImportError("trimesh is required. Install with: pip install trimesh")

    scene = trimesh.load(str(path))

    # Handle scene vs single mesh
    if isinstance(scene, trimesh.Scene):
        if len(scene.geometry) == 0:
            raise ValueError("No geometry found in GLB file")
        mesh = list(scene.geometry.values())[0]
    else:
        mesh = scene

    vertices = np.array(mesh.vertices, dtype=np.float32)
    faces = np.array(mesh.faces, dtype=np.int32)

    # trimesh doesn't preserve morph targets well, return empty
    morph_deltas = np.zeros((0, vertices.shape[0], 3), dtype=np.float32)
    morph_names = []

    normals = None
    if hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None:
        normals = np.array(mesh.vertex_normals, dtype=np.float32)

    return MeshData(
        vertices=vertices,
        faces=faces,
        morph_deltas=morph_deltas,
        morph_names=morph_names,
        normals=normals,
    )


# Convenience functions for quick data checks
def print_glb_info(path: Union[str, Path]) -> None:
    """Print summary information about a GLB file."""
    mesh_data = load_glb(path)
    print(f"GLB: {path}")
    print(f"  Vertices: {mesh_data.n_vertices}")
    print(f"  Faces: {mesh_data.n_faces}")
    print(f"  Morph targets: {mesh_data.n_morphs}")
    if mesh_data.morph_names:
        print(f"  Target names: {mesh_data.morph_names[:5]}{'...' if len(mesh_data.morph_names) > 5 else ''}")
    print(f"  Has normals: {mesh_data.normals is not None}")
    print(f"  Has UVs: {mesh_data.uvs is not None}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print_glb_info(sys.argv[1])
    else:
        print("Usage: python -m src.io_gltf <path_to_glb>")
