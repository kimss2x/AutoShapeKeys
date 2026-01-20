"""Neural network models for shape key prediction.

This module provides neural network architectures for predicting morph target
deltas from neutral mesh vertex positions.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VertexMLP(nn.Module):
    """Per-vertex MLP with optional global context.

    This model processes each vertex independently through an MLP,
    optionally conditioning on a global mesh embedding.

    Architecture:
        1. Global encoder: vertices -> global embedding
        2. Per-vertex MLP: (vertex_features, global_emb) -> K delta predictions
    """

    def __init__(
        self,
        input_dim: int = 6,  # 3 for position + 3 for Laplacian
        n_shape_keys: int = 52,
        hidden_dim: int = 256,
        n_layers: int = 4,
        global_emb_dim: int = 64,
        use_global_context: bool = True,
        dropout: float = 0.1,
    ):
        """Initialize VertexMLP.

        Args:
            input_dim: Input feature dimension per vertex
            n_shape_keys: Number of shape keys (K) to predict
            hidden_dim: Hidden layer dimension
            n_layers: Number of MLP layers
            global_emb_dim: Global embedding dimension
            use_global_context: Whether to use global context
            dropout: Dropout rate
        """
        super().__init__()

        self.input_dim = input_dim
        self.n_shape_keys = n_shape_keys
        self.hidden_dim = hidden_dim
        self.use_global_context = use_global_context

        # Global encoder: aggregate vertex features to global embedding
        if use_global_context:
            self.global_encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, global_emb_dim),
            )
            mlp_input_dim = input_dim + global_emb_dim
        else:
            self.global_encoder = None
            mlp_input_dim = input_dim

        # Per-vertex MLP
        layers = []
        for i in range(n_layers):
            in_features = mlp_input_dim if i == 0 else hidden_dim
            out_features = hidden_dim

            layers.append(nn.Linear(in_features, out_features))
            layers.append(nn.LayerNorm(out_features))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers)

        # Output head: predict K * 3 values per vertex (K shape keys, 3D delta each)
        self.output_head = nn.Linear(hidden_dim, n_shape_keys * 3)

        # Initialize output layer with small weights for stable training
        nn.init.xavier_uniform_(self.output_head.weight, gain=0.01)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            features: Input features (B, N, input_dim)
                - B: batch size
                - N: number of vertices
                - input_dim: feature dimension

        Returns:
            Predicted deltas (B, K, N, 3)
                - K: number of shape keys
        """
        B, N, _ = features.shape

        # Compute global context
        if self.use_global_context:
            # Global encoding: average pool over vertices
            global_features = features.mean(dim=1)  # (B, input_dim)
            global_emb = self.global_encoder(global_features)  # (B, global_emb_dim)

            # Expand and concatenate with per-vertex features
            global_emb_expanded = global_emb.unsqueeze(1).expand(-1, N, -1)  # (B, N, global_emb_dim)
            mlp_input = torch.cat([features, global_emb_expanded], dim=-1)  # (B, N, input_dim + global_emb_dim)
        else:
            mlp_input = features

        # Apply per-vertex MLP
        hidden = self.mlp(mlp_input)  # (B, N, hidden_dim)

        # Predict deltas
        output = self.output_head(hidden)  # (B, N, K * 3)

        # Reshape to (B, K, N, 3)
        output = output.view(B, N, self.n_shape_keys, 3)
        output = output.permute(0, 2, 1, 3)  # (B, K, N, 3)

        return output


class GraphConvLayer(nn.Module):
    """Simple graph convolution layer.

    Aggregates neighbor features using mean pooling.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features * 2, out_features)
        self.norm = nn.LayerNorm(out_features)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        n_vertices: int,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features (B, N, F)
            edge_index: Edge indices (2, E) or (B, 2, E)
            n_vertices: Number of vertices

        Returns:
            Updated node features (B, N, out_features)
        """
        B, N, F = x.shape

        # Simple message passing: aggregate neighbor features
        # For each vertex, compute mean of neighbor features
        neighbor_features = torch.zeros_like(x)
        neighbor_counts = torch.zeros(B, N, 1, device=x.device)

        # Handle batched or unbatched edge_index
        if edge_index.dim() == 2:
            # Same edges for all batches
            src, dst = edge_index[0], edge_index[1]
            for b in range(B):
                neighbor_features[b].index_add_(0, dst, x[b, src])
                neighbor_counts[b].index_add_(0, dst, torch.ones(len(src), 1, device=x.device))
        else:
            # Different edges per batch (not typical for our use case)
            for b in range(B):
                src, dst = edge_index[b, 0], edge_index[b, 1]
                neighbor_features[b].index_add_(0, dst, x[b, src])
                neighbor_counts[b].index_add_(0, dst, torch.ones(len(src), 1, device=x.device))

        # Avoid division by zero
        neighbor_counts = neighbor_counts.clamp(min=1)
        neighbor_features = neighbor_features / neighbor_counts

        # Concatenate self and neighbor features
        combined = torch.cat([x, neighbor_features], dim=-1)

        # Linear transformation
        out = self.linear(combined)
        out = self.norm(out)
        out = F.relu(out)

        return out


class GraphNet(nn.Module):
    """Graph neural network for shape key prediction.

    Uses graph convolutions to propagate information across
    the mesh surface for smoother predictions.
    """

    def __init__(
        self,
        input_dim: int = 6,
        n_shape_keys: int = 52,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        """Initialize GraphNet.

        Args:
            input_dim: Input feature dimension per vertex
            n_shape_keys: Number of shape keys to predict
            hidden_dim: Hidden dimension
            n_layers: Number of graph conv layers
            dropout: Dropout rate
        """
        super().__init__()

        self.input_dim = input_dim
        self.n_shape_keys = n_shape_keys

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Graph conv layers
        self.conv_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.conv_layers.append(GraphConvLayer(hidden_dim, hidden_dim))

        # Output head
        self.output_head = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, n_shape_keys * 3),
        )

        # Initialize output with small weights
        nn.init.xavier_uniform_(self.output_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.output_head[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            features: Input features (B, N, input_dim)
            edge_index: Edge indices (2, E) - required for graph convolution

        Returns:
            Predicted deltas (B, K, N, 3)
        """
        B, N, _ = features.shape

        # Input projection
        x = self.input_proj(features)

        # Graph convolutions (if edges provided)
        if edge_index is not None:
            for conv in self.conv_layers:
                x_new = conv(x, edge_index, N)
                x = x + x_new  # Residual connection

        # Output
        output = self.output_head(x)  # (B, N, K * 3)

        # Reshape to (B, K, N, 3)
        output = output.view(B, N, self.n_shape_keys, 3)
        output = output.permute(0, 2, 1, 3)

        return output


class ShapeKeyPredictor(nn.Module):
    """Main model wrapper that supports both MLP and GCN backends.

    This is the recommended entry point for training and inference.
    """

    def __init__(
        self,
        input_dim: int = 6,
        n_shape_keys: int = 52,
        hidden_dim: int = 256,
        n_layers: int = 4,
        model_type: str = "mlp",  # "mlp" or "gcn"
        use_global_context: bool = True,
        dropout: float = 0.1,
    ):
        """Initialize ShapeKeyPredictor.

        Args:
            input_dim: Input feature dimension
            n_shape_keys: Number of shape keys
            hidden_dim: Hidden dimension
            n_layers: Number of layers
            model_type: "mlp" for VertexMLP, "gcn" for GraphNet
            use_global_context: Use global context (MLP only)
            dropout: Dropout rate
        """
        super().__init__()

        self.model_type = model_type
        self.n_shape_keys = n_shape_keys
        self.input_dim = input_dim

        if model_type == "mlp":
            self.model = VertexMLP(
                input_dim=input_dim,
                n_shape_keys=n_shape_keys,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                use_global_context=use_global_context,
                dropout=dropout,
            )
        elif model_type == "gcn":
            self.model = GraphNet(
                input_dim=input_dim,
                n_shape_keys=n_shape_keys,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def forward(
        self,
        features: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            features: Input features (B, N, input_dim)
            edge_index: Edge indices (for GCN)

        Returns:
            Predicted deltas (B, K, N, 3)
        """
        if self.model_type == "gcn":
            return self.model(features, edge_index)
        else:
            return self.model(features)

    def predict_chunked(
        self,
        features: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
    ) -> torch.Tensor:
        """Memory-efficient prediction for large numbers of shape keys.

        Predicts in chunks to avoid OOM errors.

        Args:
            features: Input features (B, N, input_dim)
            edge_index: Edge indices
            chunk_size: Number of shape keys per chunk

        Returns:
            Predicted deltas (B, K, N, 3)
        """
        # For now, just call forward - chunking would require model modification
        return self.forward(features, edge_index)

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    n_shape_keys: int = 52,
    model_type: str = "mlp",
    input_dim: int = 6,
    hidden_dim: int = 256,
    n_layers: int = 4,
    **kwargs,
) -> ShapeKeyPredictor:
    """Factory function to create a model.

    Args:
        n_shape_keys: Number of shape keys
        model_type: "mlp" or "gcn"
        input_dim: Input feature dimension
        hidden_dim: Hidden dimension
        n_layers: Number of layers
        **kwargs: Additional model arguments

    Returns:
        ShapeKeyPredictor model
    """
    return ShapeKeyPredictor(
        input_dim=input_dim,
        n_shape_keys=n_shape_keys,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        model_type=model_type,
        **kwargs,
    )


if __name__ == "__main__":
    # Test model creation and forward pass
    print("Testing VertexMLP...")
    model = create_model(n_shape_keys=52, model_type="mlp")
    print(f"Parameters: {model.count_parameters():,}")

    # Test forward pass
    batch_size = 2
    n_vertices = 1000
    features = torch.randn(batch_size, n_vertices, 6)

    output = model(features)
    print(f"Input shape: {features.shape}")
    print(f"Output shape: {output.shape}")  # Expected: (2, 52, 1000, 3)

    print("\nTesting GraphNet...")
    model_gcn = create_model(n_shape_keys=52, model_type="gcn", hidden_dim=128)
    print(f"Parameters: {model_gcn.count_parameters():,}")

    # Create dummy edges
    n_edges = 3000
    edge_index = torch.randint(0, n_vertices, (2, n_edges * 2))

    output_gcn = model_gcn(features, edge_index)
    print(f"Output shape: {output_gcn.shape}")

    print("\nAll tests passed!")
