"""PyTorch Dataset for face shape key training data.

This module provides Dataset classes for loading augmented mesh data
and preparing it for training the shape key prediction network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ShapeKeyDataset(Dataset):
    """PyTorch Dataset for shape key prediction training.

    Loads pre-generated .npz files containing augmented meshes and target deltas.

    Attributes:
        data_dir: Directory containing .npz sample files
        sample_paths: List of paths to sample files
        metadata: Dictionary with dataset metadata
        compute_laplacian: Whether to compute Laplacian coordinates as features
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        compute_laplacian: bool = True,
        normalize_positions: bool = True,
        normalize_deltas: bool = True,
        cache_in_memory: bool = False,
    ):
        """Initialize dataset.

        Args:
            data_dir: Directory containing .npz files from augmentation
            compute_laplacian: Whether to compute Laplacian coords as input features
            normalize_positions: Whether to normalize vertex positions
            normalize_deltas: Whether to normalize target deltas
            cache_in_memory: Whether to cache all data in memory
        """
        self.data_dir = Path(data_dir)
        self.compute_laplacian = compute_laplacian
        self.normalize_positions = normalize_positions
        self.normalize_deltas = normalize_deltas
        self.cache_in_memory = cache_in_memory

        # Load metadata
        meta_path = self.data_dir / "metadata.npz"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        meta = np.load(meta_path, allow_pickle=True)
        self.metadata = {
            'n_samples': int(meta['n_samples']),
            'n_vertices': int(meta['n_vertices']),
            'n_faces': int(meta['n_faces']),
            'n_morphs': int(meta['n_morphs']),
            'morph_names': list(meta['morph_names']),
            'original_vertices': meta['original_vertices'],
            'original_deltas': meta['original_deltas'],
            'faces': meta['faces'],
            'edges': meta['edges'],
        }

        # Find sample files
        self.sample_paths = sorted(self.data_dir.glob("sample_*.npz"))
        if len(self.sample_paths) == 0:
            raise FileNotFoundError(f"No sample files found in {self.data_dir}")

        # Build adjacency for Laplacian computation
        if self.compute_laplacian:
            self._build_adjacency()

        # Compute normalization statistics
        if self.normalize_positions or self.normalize_deltas:
            self._compute_normalization_stats()

        # Memory cache
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if self.cache_in_memory:
            self._load_all_to_cache()

    def _build_adjacency(self) -> None:
        """Build adjacency list from faces for Laplacian computation."""
        n_verts = self.metadata['n_vertices']
        faces = self.metadata['faces']

        self.adjacency_list: List[List[int]] = [[] for _ in range(n_verts)]
        for face in faces:
            for i in range(3):
                v0, v1 = face[i], face[(i + 1) % 3]
                if v1 not in self.adjacency_list[v0]:
                    self.adjacency_list[v0].append(v1)
                if v0 not in self.adjacency_list[v1]:
                    self.adjacency_list[v1].append(v0)

    def _compute_normalization_stats(self) -> None:
        """Compute mean and std for normalization."""
        # Sample a few files to compute statistics
        n_stat_samples = min(10, len(self.sample_paths))

        all_vertices = []
        all_deltas = []

        for i in range(n_stat_samples):
            data = np.load(self.sample_paths[i])
            all_vertices.append(data['vertices'])
            all_deltas.append(data['deltas'])

        all_vertices = np.stack(all_vertices)  # (N_samples, N_verts, 3)
        all_deltas = np.concatenate([d.reshape(-1, 3) for d in all_deltas])  # (N*K*N_verts, 3)

        # Position statistics (per-axis)
        self.pos_mean = all_vertices.mean(axis=(0, 1)).astype(np.float32)
        self.pos_std = all_vertices.std(axis=(0, 1)).astype(np.float32) + 1e-8

        # Delta statistics (global)
        self.delta_std = all_deltas.std() + 1e-8

    def _compute_laplacian_coords(self, vertices: np.ndarray) -> np.ndarray:
        """Compute Laplacian coordinates for vertices.

        Laplacian coords = vertex - average of neighbors
        These capture local shape information.

        Args:
            vertices: Vertex positions (N, 3)

        Returns:
            Laplacian coordinates (N, 3)
        """
        n_verts = vertices.shape[0]
        laplacian = np.zeros_like(vertices)

        for i in range(n_verts):
            neighbors = self.adjacency_list[i]
            if len(neighbors) > 0:
                neighbor_avg = vertices[neighbors].mean(axis=0)
                laplacian[i] = vertices[i] - neighbor_avg
            else:
                laplacian[i] = 0

        return laplacian

    def _load_all_to_cache(self) -> None:
        """Load all samples into memory cache."""
        print(f"Loading {len(self.sample_paths)} samples into memory...")
        for i in range(len(self.sample_paths)):
            self._cache[i] = self._load_sample(i)

    def _load_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load a single sample from disk.

        Args:
            idx: Sample index

        Returns:
            (features, target_deltas) tuple
        """
        data = np.load(self.sample_paths[idx])
        vertices = data['vertices']
        deltas = data['deltas']

        return vertices, deltas

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a training sample.

        Returns dictionary with:
            - 'vertices': (N, 3) normalized vertex positions
            - 'features': (N, F) input features (positions + optional Laplacian)
            - 'deltas': (K, N, 3) target morph deltas
            - 'edges': (E, 2) edge indices for loss computation
        """
        # Load from cache or disk
        if idx in self._cache:
            vertices, deltas = self._cache[idx]
        else:
            vertices, deltas = self._load_sample(idx)

        vertices = vertices.copy()
        deltas = deltas.copy()

        # Normalize positions
        if self.normalize_positions:
            vertices = (vertices - self.pos_mean) / self.pos_std

        # Normalize deltas
        if self.normalize_deltas:
            deltas = deltas / self.delta_std

        # Build features
        if self.compute_laplacian:
            # Need original (unnormalized) vertices for Laplacian
            orig_vertices, _ = self._load_sample(idx) if idx not in self._cache else self._cache[idx]
            laplacian = self._compute_laplacian_coords(orig_vertices)
            # Normalize Laplacian too
            if self.normalize_positions:
                laplacian = laplacian / self.pos_std
            features = np.concatenate([vertices, laplacian], axis=1)  # (N, 6)
        else:
            features = vertices  # (N, 3)

        return {
            'vertices': torch.from_numpy(vertices.astype(np.float32)),
            'features': torch.from_numpy(features.astype(np.float32)),
            'deltas': torch.from_numpy(deltas.astype(np.float32)),
            'edges': torch.from_numpy(self.metadata['edges'].astype(np.int64)),
        }

    def get_denormalization_params(self) -> Dict[str, float]:
        """Get parameters needed to denormalize predictions."""
        return {
            'delta_std': self.delta_std if self.normalize_deltas else 1.0,
        }

    def denormalize_deltas(self, deltas: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Denormalize predicted deltas back to original scale."""
        if self.normalize_deltas:
            return deltas * self.delta_std
        return deltas


class InferenceDataset:
    """Simple container for inference-time mesh data.

    Unlike the training dataset, this doesn't load from .npz files
    but directly from a mesh.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        normalize_positions: bool = True,
        pos_mean: Optional[np.ndarray] = None,
        pos_std: Optional[np.ndarray] = None,
    ):
        """Initialize inference dataset.

        Args:
            vertices: Vertex positions (N, 3)
            faces: Face indices (F, 3)
            normalize_positions: Whether to normalize
            pos_mean: Position mean for normalization (from training)
            pos_std: Position std for normalization (from training)
        """
        self.vertices = vertices.astype(np.float32)
        self.faces = faces.astype(np.int32)
        self.normalize_positions = normalize_positions

        # Build adjacency
        self._build_adjacency()

        # Normalization params
        if normalize_positions:
            if pos_mean is None:
                self.pos_mean = vertices.mean(axis=0).astype(np.float32)
            else:
                self.pos_mean = pos_mean.astype(np.float32)

            if pos_std is None:
                self.pos_std = vertices.std(axis=0).astype(np.float32) + 1e-8
            else:
                self.pos_std = pos_std.astype(np.float32)
        else:
            self.pos_mean = np.zeros(3, dtype=np.float32)
            self.pos_std = np.ones(3, dtype=np.float32)

    def _build_adjacency(self) -> None:
        """Build adjacency list from faces."""
        n_verts = self.vertices.shape[0]
        self.adjacency_list: List[List[int]] = [[] for _ in range(n_verts)]

        for face in self.faces:
            for i in range(3):
                v0, v1 = face[i], face[(i + 1) % 3]
                if v1 not in self.adjacency_list[v0]:
                    self.adjacency_list[v0].append(v1)
                if v0 not in self.adjacency_list[v1]:
                    self.adjacency_list[v1].append(v0)

    def _compute_laplacian_coords(self, vertices: np.ndarray) -> np.ndarray:
        """Compute Laplacian coordinates."""
        n_verts = vertices.shape[0]
        laplacian = np.zeros_like(vertices)

        for i in range(n_verts):
            neighbors = self.adjacency_list[i]
            if len(neighbors) > 0:
                neighbor_avg = vertices[neighbors].mean(axis=0)
                laplacian[i] = vertices[i] - neighbor_avg

        return laplacian

    def get_features(self, compute_laplacian: bool = True) -> torch.Tensor:
        """Get input features for the model.

        Args:
            compute_laplacian: Whether to include Laplacian coordinates

        Returns:
            Features tensor (1, N, F) ready for model input
        """
        vertices = self.vertices.copy()

        # Normalize
        if self.normalize_positions:
            vertices_norm = (vertices - self.pos_mean) / self.pos_std
        else:
            vertices_norm = vertices

        # Compute Laplacian on original positions
        if compute_laplacian:
            laplacian = self._compute_laplacian_coords(self.vertices)
            if self.normalize_positions:
                laplacian = laplacian / self.pos_std
            features = np.concatenate([vertices_norm, laplacian], axis=1)
        else:
            features = vertices_norm

        # Add batch dimension
        features = torch.from_numpy(features.astype(np.float32)).unsqueeze(0)

        return features


def create_dataloader(
    data_dir: Union[str, Path],
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    **dataset_kwargs,
) -> Tuple[DataLoader, ShapeKeyDataset]:
    """Create a DataLoader for training.

    Args:
        data_dir: Directory containing .npz files
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        **dataset_kwargs: Additional arguments for ShapeKeyDataset

    Returns:
        (dataloader, dataset) tuple
    """
    dataset = ShapeKeyDataset(data_dir, **dataset_kwargs)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return dataloader, dataset


if __name__ == "__main__":
    # Test dataset loading
    import argparse

    parser = argparse.ArgumentParser(description="Test dataset loading")
    parser.add_argument("--data_dir", required=True, help="Data directory")

    args = parser.parse_args()

    print(f"Loading dataset from {args.data_dir}...")
    dataset = ShapeKeyDataset(args.data_dir)

    print(f"Dataset size: {len(dataset)}")
    print(f"Metadata: {dataset.metadata}")

    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"  vertices shape: {sample['vertices'].shape}")
    print(f"  features shape: {sample['features'].shape}")
    print(f"  deltas shape: {sample['deltas'].shape}")
    print(f"  edges shape: {sample['edges'].shape}")
