"""Inference script for applying predicted shape keys to new meshes.

This module provides inference functionality to:
1. Load a trained model
2. Apply it to a new mesh
3. Output a GLB file with predicted morph targets
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .dataset import InferenceDataset
from .io_gltf import MeshData, load_glb, load_shape_names, save_glb, verify_topology_match
from .model import ShapeKeyPredictor, create_model


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device = torch.device('cpu'),
) -> Tuple[ShapeKeyPredictor, Dict]:
    """Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        (model, config) tuple
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    # Create model with saved config
    model = create_model(
        n_shape_keys=config.get('n_shape_keys', 52),
        model_type=config.get('model_type', 'mlp'),
        input_dim=config.get('input_dim', 6),
        hidden_dim=config.get('hidden_dim', 256),
        n_layers=config.get('n_layers', 4),
        use_global_context=config.get('use_global_context', True),
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config


def load_normalization_params(run_dir: Path) -> Dict:
    """Load normalization parameters from training run.

    Args:
        run_dir: Training run directory

    Returns:
        Dictionary with normalization parameters
    """
    norm_path = run_dir / "normalization.json"
    if norm_path.exists():
        with open(norm_path, 'r') as f:
            return json.load(f)
    return {}


def predict_shape_keys(
    model: ShapeKeyPredictor,
    mesh_data: MeshData,
    norm_params: Optional[Dict] = None,
    device: torch.device = torch.device('cpu'),
) -> np.ndarray:
    """Predict shape key deltas for a mesh.

    Args:
        model: Trained ShapeKeyPredictor
        mesh_data: Input mesh (neutral pose)
        norm_params: Normalization parameters from training
        device: Computation device

    Returns:
        Predicted deltas (K, N, 3) as numpy array
    """
    # Prepare input data
    pos_mean = None
    pos_std = None

    if norm_params:
        pos_mean = np.array(norm_params.get('pos_mean', [0, 0, 0]), dtype=np.float32)
        pos_std = np.array(norm_params.get('pos_std', [1, 1, 1]), dtype=np.float32)

    inference_data = InferenceDataset(
        vertices=mesh_data.vertices,
        faces=mesh_data.faces,
        normalize_positions=True,
        pos_mean=pos_mean,
        pos_std=pos_std,
    )

    # Get input features
    features = inference_data.get_features(compute_laplacian=True)
    features = features.to(device)

    # Predict
    with torch.no_grad():
        pred_deltas = model(features)  # (1, K, N, 3)

    # Convert to numpy and remove batch dimension
    pred_deltas = pred_deltas.squeeze(0).cpu().numpy()  # (K, N, 3)

    # Denormalize deltas
    if norm_params and 'delta_std' in norm_params:
        pred_deltas = pred_deltas * norm_params['delta_std']

    return pred_deltas.astype(np.float32)


def validate_prediction(
    pred_deltas: np.ndarray,
    mesh_data: MeshData,
    shape_names: List[str],
) -> Tuple[bool, List[str]]:
    """Validate predicted deltas.

    Args:
        pred_deltas: Predicted deltas (K, N, 3)
        mesh_data: Target mesh
        shape_names: Shape key names

    Returns:
        (is_valid, warnings) tuple
    """
    warnings = []

    # Check vertex count match
    if pred_deltas.shape[1] != mesh_data.n_vertices:
        warnings.append(
            f"Vertex count mismatch: predicted {pred_deltas.shape[1]}, "
            f"mesh has {mesh_data.n_vertices}"
        )

    # Check shape key count
    if pred_deltas.shape[0] != len(shape_names):
        warnings.append(
            f"Shape key count mismatch: predicted {pred_deltas.shape[0]}, "
            f"names list has {len(shape_names)}"
        )

    # Check delta magnitudes
    max_delta = np.abs(pred_deltas).max()
    mean_delta = np.abs(pred_deltas).mean()

    # Get mesh scale for reference
    bbox = mesh_data.vertices.max(axis=0) - mesh_data.vertices.min(axis=0)
    mesh_scale = np.linalg.norm(bbox)

    if max_delta > mesh_scale * 0.5:
        warnings.append(
            f"Large deltas detected: max={max_delta:.4f}, mesh_scale={mesh_scale:.4f}. "
            "This may indicate a scale mismatch."
        )

    if max_delta < 1e-6:
        warnings.append("Warning: Predicted deltas are near zero")

    logger.info(f"Delta statistics: max={max_delta:.6f}, mean={mean_delta:.6f}")

    is_valid = len(warnings) == 0 or all("Warning" in w for w in warnings)

    return is_valid, warnings


def infer(
    checkpoint_path: str,
    input_glb: str,
    output_glb: str,
    shape_names_path: Optional[str] = None,
    reference_glb: Optional[str] = None,
) -> None:
    """Run inference on a new mesh.

    Args:
        checkpoint_path: Path to trained model checkpoint
        input_glb: Input GLB file (neutral mesh)
        output_glb: Output GLB file path
        shape_names_path: Path to shape names file
        reference_glb: Optional reference GLB to verify topology match
    """
    checkpoint_path = Path(checkpoint_path)
    input_glb = Path(input_glb)
    output_glb = Path(output_glb)

    # Determine run directory for normalization params
    run_dir = checkpoint_path.parent

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading model from {checkpoint_path}...")
    model, config = load_model_from_checkpoint(checkpoint_path, device)
    logger.info(f"Model loaded: {model.count_parameters():,} parameters")

    # Load normalization parameters
    norm_params = load_normalization_params(run_dir)

    # Load input mesh
    logger.info(f"Loading input mesh from {input_glb}...")
    mesh_data = load_glb(input_glb)
    logger.info(f"  Vertices: {mesh_data.n_vertices}, Faces: {mesh_data.n_faces}")

    # Verify topology if reference provided
    if reference_glb:
        ref_mesh = load_glb(reference_glb)
        match, msg = verify_topology_match(mesh_data, ref_mesh)
        if not match:
            logger.warning(f"Topology mismatch with reference: {msg}")
        else:
            logger.info("Topology matches reference mesh")

    # Load shape names
    if shape_names_path:
        shape_names = load_shape_names(shape_names_path)
    else:
        # Try to get from training metadata
        meta_path = run_dir / "metadata.npz" if run_dir else None
        data_dir = Path(config.get('data_dir', 'data/npz'))
        meta_path = data_dir / "metadata.npz"

        if meta_path and meta_path.exists():
            meta = np.load(meta_path, allow_pickle=True)
            shape_names = list(meta['morph_names'])
        else:
            # Generate default names
            n_keys = model.n_shape_keys
            shape_names = [f"shapekey_{i}" for i in range(n_keys)]

    logger.info(f"Shape keys: {len(shape_names)}")

    # Predict
    logger.info("Predicting shape key deltas...")
    pred_deltas = predict_shape_keys(model, mesh_data, norm_params, device)
    logger.info(f"  Predicted shape: {pred_deltas.shape}")

    # Validate
    is_valid, warnings = validate_prediction(pred_deltas, mesh_data, shape_names)
    for w in warnings:
        logger.warning(w)

    # Adjust shape names to match prediction count
    n_predicted = pred_deltas.shape[0]
    if len(shape_names) < n_predicted:
        for i in range(len(shape_names), n_predicted):
            shape_names.append(f"shapekey_{i}")
    shape_names = shape_names[:n_predicted]

    # Create output mesh data
    output_mesh = MeshData(
        vertices=mesh_data.vertices,
        faces=mesh_data.faces,
        morph_deltas=pred_deltas,
        morph_names=shape_names,
        normals=mesh_data.normals,
        uvs=mesh_data.uvs,
    )

    # Save output
    logger.info(f"Saving output to {output_glb}...")
    save_glb(output_glb, output_mesh)
    logger.info("Done!")

    # Print summary
    print("\n" + "=" * 50)
    print("Inference Summary")
    print("=" * 50)
    print(f"Input: {input_glb}")
    print(f"Output: {output_glb}")
    print(f"Vertices: {mesh_data.n_vertices}")
    print(f"Shape keys: {len(shape_names)}")
    print(f"  Names: {shape_names[:5]}{'...' if len(shape_names) > 5 else ''}")
    print("=" * 50)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Apply trained shape key model to new mesh",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--ckpt", required=True,
                        help="Path to model checkpoint (best.pt)")
    parser.add_argument("--input_glb", required=True,
                        help="Input GLB file (neutral pose)")
    parser.add_argument("--output_glb", required=True,
                        help="Output GLB file with morph targets")
    parser.add_argument("--shape_names",
                        help="Text file with shape key names (one per line)")
    parser.add_argument("--reference_glb",
                        help="Reference GLB to verify topology match")

    args = parser.parse_args()

    infer(
        checkpoint_path=args.ckpt,
        input_glb=args.input_glb,
        output_glb=args.output_glb,
        shape_names_path=args.shape_names,
        reference_glb=args.reference_glb,
    )


if __name__ == "__main__":
    main()
