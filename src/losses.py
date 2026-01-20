"""Loss functions for shape key prediction training.

This module provides loss functions including:
- Data loss (MSE/L1)
- Laplacian smoothness regularization
- Edge length regularization
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossConfig:
    """Configuration for loss weights.

    Attributes:
        weight_data: Weight for data loss (MSE)
        weight_laplacian: Weight for Laplacian smoothness loss
        weight_edge: Weight for edge length loss
        use_l1: Use L1 loss instead of L2 for data term
    """
    weight_data: float = 1.0
    weight_laplacian: float = 0.1
    weight_edge: float = 0.01
    use_l1: bool = False


def data_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    use_l1: bool = False,
) -> torch.Tensor:
    """Compute data loss between predicted and target deltas.

    Args:
        pred: Predicted deltas (B, K, N, 3)
        target: Target deltas (B, K, N, 3)
        use_l1: Use L1 loss instead of MSE

    Returns:
        Scalar loss value
    """
    if use_l1:
        return F.l1_loss(pred, target)
    else:
        return F.mse_loss(pred, target)


def laplacian_smoothness_loss(
    deltas: torch.Tensor,
    adjacency_indices: torch.Tensor,
    adjacency_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute Laplacian smoothness loss on predicted deltas.

    This loss encourages deltas to be smooth across the mesh surface,
    penalizing high-frequency jitter.

    L_lap = ||delta_i - mean(delta_neighbors)||^2

    Args:
        deltas: Predicted deltas (B, K, N, 3)
        adjacency_indices: Sparse adjacency representation.
            Can be (2, E) edge indices or precomputed neighbor means.
        adjacency_weights: Optional weights for adjacency

    Returns:
        Scalar loss value
    """
    B, K, N, _ = deltas.shape

    # Flatten to (B*K, N, 3) for easier processing
    deltas_flat = deltas.view(B * K, N, 3)

    # Compute neighbor mean for each vertex
    # adjacency_indices is (2, E) where E is number of edges
    src, dst = adjacency_indices[0], adjacency_indices[1]

    # Accumulate neighbor deltas
    neighbor_sum = torch.zeros_like(deltas_flat)
    neighbor_count = torch.zeros(B * K, N, 1, device=deltas.device)

    # Scatter add for all batches
    for bk in range(B * K):
        neighbor_sum[bk].index_add_(0, dst, deltas_flat[bk, src])
        neighbor_count[bk].index_add_(0, dst, torch.ones(len(src), 1, device=deltas.device))

    # Avoid division by zero
    neighbor_count = neighbor_count.clamp(min=1)
    neighbor_mean = neighbor_sum / neighbor_count

    # Laplacian = vertex - mean(neighbors)
    laplacian = deltas_flat - neighbor_mean

    # MSE of Laplacian (should be small for smooth surfaces)
    loss = (laplacian ** 2).mean()

    return loss


def laplacian_smoothness_loss_simple(
    deltas: torch.Tensor,
    edges: torch.Tensor,
) -> torch.Tensor:
    """Simplified Laplacian smoothness using edge differences.

    Instead of computing full Laplacian, penalize differences along edges.
    L_lap = ||delta_i - delta_j||^2 for each edge (i, j)

    Args:
        deltas: Predicted deltas (B, K, N, 3)
        edges: Edge indices (E, 2)

    Returns:
        Scalar loss value
    """
    B, K, N, _ = deltas.shape

    # Get deltas at edge endpoints
    src_idx = edges[:, 0]  # (E,)
    dst_idx = edges[:, 1]  # (E,)

    # Extract deltas: (B, K, E, 3)
    deltas_src = deltas[:, :, src_idx, :]
    deltas_dst = deltas[:, :, dst_idx, :]

    # Edge differences
    edge_diff = deltas_src - deltas_dst

    # MSE of edge differences
    loss = (edge_diff ** 2).mean()

    return loss


def edge_length_loss(
    base_vertices: torch.Tensor,
    deltas: torch.Tensor,
    edges: torch.Tensor,
) -> torch.Tensor:
    """Compute edge length preservation loss.

    This loss encourages the predicted deformation to preserve edge lengths,
    preventing shear and excessive stretching.

    Args:
        base_vertices: Base mesh vertices (B, N, 3)
        deltas: Predicted deltas (B, K, N, 3)
        edges: Edge indices (E, 2)

    Returns:
        Scalar loss value
    """
    B, K, N, _ = deltas.shape
    E = edges.shape[0]

    src_idx = edges[:, 0]
    dst_idx = edges[:, 1]

    # Original edge lengths
    v_src = base_vertices[:, src_idx, :]  # (B, E, 3)
    v_dst = base_vertices[:, dst_idx, :]  # (B, E, 3)
    orig_edge_len = torch.norm(v_src - v_dst, dim=-1)  # (B, E)

    # Deformed edge lengths for each shape key
    # Expand base vertices for each shape key
    v_src_exp = v_src.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, E, 3)
    v_dst_exp = v_dst.unsqueeze(1).expand(-1, K, -1, -1)

    # Get deltas at edge endpoints
    d_src = deltas[:, :, src_idx, :]  # (B, K, E, 3)
    d_dst = deltas[:, :, dst_idx, :]

    # Deformed positions
    v_src_def = v_src_exp + d_src
    v_dst_def = v_dst_exp + d_dst

    # Deformed edge lengths
    def_edge_len = torch.norm(v_src_def - v_dst_def, dim=-1)  # (B, K, E)

    # Original edge lengths expanded for comparison
    orig_edge_len_exp = orig_edge_len.unsqueeze(1).expand(-1, K, -1)  # (B, K, E)

    # Relative length change
    # (We allow some stretching, but penalize large changes)
    rel_change = (def_edge_len - orig_edge_len_exp) / (orig_edge_len_exp + 1e-8)

    # Squared loss on relative change
    loss = (rel_change ** 2).mean()

    return loss


class ShapeKeyLoss(nn.Module):
    """Combined loss function for shape key prediction.

    Combines data loss with smoothness and edge regularization.
    """

    def __init__(self, config: Optional[LossConfig] = None):
        """Initialize loss function.

        Args:
            config: Loss configuration with weights
        """
        super().__init__()
        self.config = config or LossConfig()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        vertices: Optional[torch.Tensor] = None,
        edges: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined loss.

        Args:
            pred: Predicted deltas (B, K, N, 3)
            target: Target deltas (B, K, N, 3)
            vertices: Base vertices (B, N, 3), needed for edge loss
            edges: Edge indices (E, 2), needed for smoothness/edge losses

        Returns:
            (total_loss, loss_dict) tuple
            - total_loss: Combined scalar loss
            - loss_dict: Dictionary of individual loss values for logging
        """
        losses = {}

        # Data loss
        l_data = data_loss(pred, target, use_l1=self.config.use_l1)
        losses['data'] = l_data.item()

        total = self.config.weight_data * l_data

        # Laplacian smoothness loss
        if edges is not None and self.config.weight_laplacian > 0:
            l_lap = laplacian_smoothness_loss_simple(pred, edges)
            losses['laplacian'] = l_lap.item()
            total = total + self.config.weight_laplacian * l_lap

        # Edge length loss
        if vertices is not None and edges is not None and self.config.weight_edge > 0:
            l_edge = edge_length_loss(vertices, pred, edges)
            losses['edge'] = l_edge.item()
            total = total + self.config.weight_edge * l_edge

        losses['total'] = total.item()

        return total, losses


def create_loss_function(
    weight_data: float = 1.0,
    weight_laplacian: float = 0.1,
    weight_edge: float = 0.01,
    use_l1: bool = False,
) -> ShapeKeyLoss:
    """Factory function to create loss function.

    Args:
        weight_data: Weight for data loss
        weight_laplacian: Weight for Laplacian smoothness
        weight_edge: Weight for edge length preservation
        use_l1: Use L1 instead of L2 for data term

    Returns:
        ShapeKeyLoss instance
    """
    config = LossConfig(
        weight_data=weight_data,
        weight_laplacian=weight_laplacian,
        weight_edge=weight_edge,
        use_l1=use_l1,
    )
    return ShapeKeyLoss(config)


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")

    B, K, N = 2, 52, 1000
    E = 2800

    # Create dummy data
    pred = torch.randn(B, K, N, 3)
    target = torch.randn(B, K, N, 3)
    vertices = torch.randn(B, N, 3)
    edges = torch.randint(0, N, (E, 2))

    # Test individual losses
    print(f"Data loss: {data_loss(pred, target):.6f}")
    print(f"Laplacian loss: {laplacian_smoothness_loss_simple(pred, edges):.6f}")
    print(f"Edge loss: {edge_length_loss(vertices, pred, edges):.6f}")

    # Test combined loss
    loss_fn = create_loss_function()
    total, losses = loss_fn(pred, target, vertices, edges)
    print(f"\nCombined loss: {total:.6f}")
    print(f"Loss breakdown: {losses}")

    print("\nAll tests passed!")
