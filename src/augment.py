"""Mesh augmentation utilities for generating identity perturbations.

This module provides functions to create augmented neutral meshes by applying
various perturbations while preserving topology and vertex order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from .io_gltf import MeshData


@dataclass
class AugmentConfig:
    """Configuration for mesh augmentation.

    Attributes:
        noise_scale: Scale of random noise (relative to mesh bounding box)
        smooth_iterations: Number of Laplacian smoothing iterations for noise
        scale_range: (min, max) range for global scale jitter
        rotation_range: Maximum rotation angle in degrees for each axis
        translation_range: Max translation (relative to bounding box diagonal)
        region_scale_range: (min, max) scale for regional deformations
        use_region_scaling: Whether to apply region-based scaling
        adapt_deltas_to_local_frame: Whether to adapt morph deltas to local frames
        seed: Random seed for reproducibility
    """
    noise_scale: float = 0.02
    smooth_iterations: int = 5
    scale_range: Tuple[float, float] = (0.95, 1.05)
    rotation_range: float = 5.0  # degrees
    translation_range: float = 0.02
    region_scale_range: Tuple[float, float] = (0.9, 1.1)
    use_region_scaling: bool = False
    adapt_deltas_to_local_frame: bool = False
    seed: Optional[int] = None


def compute_laplacian_matrix(
    n_vertices: int,
    adjacency_list: List[List[int]],
) -> csr_matrix:
    """Compute the Laplacian matrix for a mesh.

    Args:
        n_vertices: Number of vertices
        adjacency_list: List of neighbor indices for each vertex

    Returns:
        Sparse Laplacian matrix (N, N)
    """
    row_indices = []
    col_indices = []
    values = []

    for i in range(n_vertices):
        neighbors = adjacency_list[i]
        n_neighbors = len(neighbors)

        if n_neighbors == 0:
            # Isolated vertex: identity
            row_indices.append(i)
            col_indices.append(i)
            values.append(1.0)
        else:
            # Diagonal entry
            row_indices.append(i)
            col_indices.append(i)
            values.append(1.0)

            # Off-diagonal entries (negative weights)
            weight = -1.0 / n_neighbors
            for j in neighbors:
                row_indices.append(i)
                col_indices.append(j)
                values.append(weight)

    return csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(n_vertices, n_vertices)
    )


def laplacian_smooth(
    vertices: np.ndarray,
    adjacency_list: List[List[int]],
    iterations: int = 1,
    weight: float = 0.5,
) -> np.ndarray:
    """Apply Laplacian smoothing to vertices.

    Args:
        vertices: Vertex positions (N, 3)
        adjacency_list: List of neighbor indices for each vertex
        iterations: Number of smoothing iterations
        weight: Smoothing weight (0-1, higher = more smoothing)

    Returns:
        Smoothed vertex positions (N, 3)
    """
    result = vertices.copy()

    for _ in range(iterations):
        new_positions = result.copy()
        for i, neighbors in enumerate(adjacency_list):
            if len(neighbors) == 0:
                continue
            # Average of neighbors
            neighbor_avg = result[neighbors].mean(axis=0)
            # Blend with current position
            new_positions[i] = result[i] * (1 - weight) + neighbor_avg * weight
        result = new_positions

    return result


def generate_smooth_noise(
    n_vertices: int,
    adjacency_list: List[List[int]],
    scale: float = 0.01,
    smooth_iterations: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate smooth, low-frequency noise for vertex perturbation.

    Args:
        n_vertices: Number of vertices
        adjacency_list: Adjacency list for smoothing
        scale: Noise magnitude
        smooth_iterations: Number of Laplacian smoothing passes
        rng: Random number generator

    Returns:
        Smooth noise vectors (N, 3)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Start with random noise
    noise = rng.standard_normal((n_vertices, 3)).astype(np.float32)

    # Smooth the noise to get low-frequency deformation
    if smooth_iterations > 0:
        noise = laplacian_smooth(noise, adjacency_list, smooth_iterations, weight=0.7)

    # Normalize and scale
    noise_magnitude = np.linalg.norm(noise, axis=1, keepdims=True)
    max_magnitude = noise_magnitude.max()
    if max_magnitude > 0:
        noise = noise / max_magnitude * scale

    return noise


def compute_procrustes_transform(
    scale_range: Tuple[float, float] = (0.95, 1.05),
    rotation_range: float = 5.0,
    translation_range: float = 0.02,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate random Procrustes-like transformation parameters.

    Args:
        scale_range: (min, max) scale factor
        rotation_range: Max rotation in degrees per axis
        translation_range: Max translation magnitude
        rng: Random number generator

    Returns:
        (rotation_matrix, translation_vector, scale_factor)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Random scale
    scale = rng.uniform(scale_range[0], scale_range[1])

    # Random rotation (small angles)
    angles = rng.uniform(-rotation_range, rotation_range, 3) * np.pi / 180

    # Build rotation matrix (Euler angles XYZ)
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    R = Rz @ Ry @ Rx

    # Random translation
    t = rng.uniform(-translation_range, translation_range, 3).astype(np.float32)

    return R.astype(np.float32), t, scale


def apply_procrustes_transform(
    vertices: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    scale: float,
    center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply Procrustes-like transformation to vertices.

    Transformation is applied around the mesh center:
    v' = scale * R * (v - center) + center + t

    Args:
        vertices: Input vertices (N, 3)
        rotation: Rotation matrix (3, 3)
        translation: Translation vector (3,)
        scale: Scale factor
        center: Optional center point; if None, uses mesh centroid

    Returns:
        Transformed vertices (N, 3)
    """
    if center is None:
        center = vertices.mean(axis=0)

    centered = vertices - center
    transformed = scale * (centered @ rotation.T) + center + translation

    return transformed.astype(np.float32)


def compute_local_frames(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute local coordinate frames for each vertex.

    Uses PCA of neighboring face normals to define local frames.

    Args:
        vertices: Vertex positions (N, 3)
        faces: Face indices (F, 3)

    Returns:
        Local frames (N, 3, 3) - each frame is [tangent, bitangent, normal]
    """
    n_vertices = vertices.shape[0]

    # Compute face normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    face_normals = np.cross(v1 - v0, v2 - v0)
    face_normals = face_normals / (np.linalg.norm(face_normals, axis=1, keepdims=True) + 1e-8)

    # Accumulate vertex normals from faces
    vertex_normals = np.zeros((n_vertices, 3), dtype=np.float32)
    for i, face in enumerate(faces):
        for vi in face:
            vertex_normals[vi] += face_normals[i]

    vertex_normals = vertex_normals / (np.linalg.norm(vertex_normals, axis=1, keepdims=True) + 1e-8)

    # Build local frames
    frames = np.zeros((n_vertices, 3, 3), dtype=np.float32)

    for i in range(n_vertices):
        n = vertex_normals[i]

        # Find a vector not parallel to normal
        if abs(n[0]) < 0.9:
            up = np.array([1, 0, 0], dtype=np.float32)
        else:
            up = np.array([0, 1, 0], dtype=np.float32)

        # Tangent and bitangent
        tangent = np.cross(up, n)
        tangent = tangent / (np.linalg.norm(tangent) + 1e-8)
        bitangent = np.cross(n, tangent)

        frames[i] = np.stack([tangent, bitangent, n], axis=0)

    return frames


def adapt_deltas_to_frame(
    deltas: np.ndarray,
    source_frames: np.ndarray,
    target_frames: np.ndarray,
) -> np.ndarray:
    """Adapt morph deltas from source to target local frames.

    This transforms deltas from source coordinate frames to target frames,
    which helps preserve the perceptual effect of shape keys across
    different base geometries.

    Args:
        deltas: Morph deltas (K, N, 3)
        source_frames: Source local frames (N, 3, 3)
        target_frames: Target local frames (N, 3, 3)

    Returns:
        Adapted deltas (K, N, 3)
    """
    k, n, _ = deltas.shape
    adapted = np.zeros_like(deltas)

    for i in range(n):
        # Transform: target_frame @ source_frame.T @ delta
        # This rotates the delta from source frame to target frame
        transform = target_frames[i] @ source_frames[i].T
        adapted[:, i, :] = deltas[:, i, :] @ transform.T

    return adapted


def augment_mesh(
    mesh_data: MeshData,
    config: AugmentConfig,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an augmented neutral mesh from source mesh.

    Args:
        mesh_data: Source mesh data with morph targets
        config: Augmentation configuration
        rng: Random number generator

    Returns:
        (augmented_vertices, target_deltas) tuple
        - augmented_vertices: (N, 3) perturbed neutral vertices
        - target_deltas: (K, N, 3) morph deltas for the augmented mesh
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)

    vertices = mesh_data.vertices.copy()
    adjacency = mesh_data.get_adjacency_list()

    # Compute bounding box for scale reference
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    bbox_diag = np.linalg.norm(bbox_max - bbox_min)

    # 1. Apply smooth noise deformation
    noise_scale = config.noise_scale * bbox_diag
    noise = generate_smooth_noise(
        mesh_data.n_vertices,
        adjacency,
        scale=noise_scale,
        smooth_iterations=config.smooth_iterations,
        rng=rng,
    )
    vertices = vertices + noise

    # 2. Apply Procrustes jitter (scale, rotation, translation)
    R, t, s = compute_procrustes_transform(
        scale_range=config.scale_range,
        rotation_range=config.rotation_range,
        translation_range=config.translation_range * bbox_diag,
        rng=rng,
    )
    vertices = apply_procrustes_transform(vertices, R, t, s)

    # 3. Prepare target deltas
    if config.adapt_deltas_to_local_frame and mesh_data.n_morphs > 0:
        # Compute local frames for original and augmented meshes
        source_frames = compute_local_frames(mesh_data.vertices, mesh_data.faces)
        target_frames = compute_local_frames(vertices, mesh_data.faces)

        # Adapt deltas to new local frames
        # Also scale deltas by the global scale factor
        target_deltas = adapt_deltas_to_frame(
            mesh_data.morph_deltas * s,
            source_frames,
            target_frames,
        )
    else:
        # Simple approach: reuse original deltas (optionally scaled)
        target_deltas = mesh_data.morph_deltas.copy() * s

    return vertices.astype(np.float32), target_deltas.astype(np.float32)


def generate_augmented_dataset(
    mesh_data: MeshData,
    n_samples: int,
    config: AugmentConfig,
    output_dir: Union[str, Path],
    seed: int = 42,
) -> List[Path]:
    """Generate multiple augmented samples and save to disk.

    Args:
        mesh_data: Source mesh data
        n_samples: Number of augmented samples to generate
        config: Augmentation configuration
        output_dir: Directory to save .npz files
        seed: Base random seed

    Returns:
        List of paths to saved .npz files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    edges = mesh_data.get_edges()

    for i in range(n_samples):
        # Create deterministic RNG for this sample
        rng = np.random.default_rng(seed + i)

        # Generate augmented data
        aug_vertices, target_deltas = augment_mesh(mesh_data, config, rng)

        # Save to npz
        output_path = output_dir / f"sample_{i:05d}.npz"
        np.savez_compressed(
            output_path,
            vertices=aug_vertices,
            deltas=target_deltas,
            faces=mesh_data.faces,
            edges=edges,
            morph_names=mesh_data.morph_names,
        )
        saved_paths.append(output_path)

    # Save metadata
    meta_path = output_dir / "metadata.npz"
    np.savez(
        meta_path,
        n_samples=n_samples,
        n_vertices=mesh_data.n_vertices,
        n_faces=mesh_data.n_faces,
        n_morphs=mesh_data.n_morphs,
        morph_names=mesh_data.morph_names,
        original_vertices=mesh_data.vertices,
        original_deltas=mesh_data.morph_deltas,
        faces=mesh_data.faces,
        edges=edges,
    )

    return saved_paths


def main():
    """CLI for generating augmented dataset."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate augmented mesh dataset")
    parser.add_argument("--input_glb", required=True, help="Input GLB with morph targets")
    parser.add_argument("--output_dir", required=True, help="Output directory for .npz files")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of samples")
    parser.add_argument("--noise_scale", type=float, default=0.02, help="Noise scale")
    parser.add_argument("--smooth_iterations", type=int, default=5, help="Smoothing iterations")
    parser.add_argument("--adapt_frames", action="store_true", help="Adapt deltas to local frames")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--shape_names", help="Optional shape names file")

    args = parser.parse_args()

    from .io_gltf import load_glb

    print(f"Loading mesh from {args.input_glb}...")
    mesh_data = load_glb(args.input_glb, args.shape_names)

    print(f"  Vertices: {mesh_data.n_vertices}")
    print(f"  Faces: {mesh_data.n_faces}")
    print(f"  Morph targets: {mesh_data.n_morphs}")

    config = AugmentConfig(
        noise_scale=args.noise_scale,
        smooth_iterations=args.smooth_iterations,
        adapt_deltas_to_local_frame=args.adapt_frames,
        seed=args.seed,
    )

    print(f"Generating {args.n_samples} augmented samples...")
    paths = generate_augmented_dataset(
        mesh_data,
        args.n_samples,
        config,
        args.output_dir,
        seed=args.seed,
    )

    print(f"Saved {len(paths)} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
