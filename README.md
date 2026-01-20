# Face ShapeKey Transfer

A machine learning tool for learning and transferring facial shape keys (morph targets) between meshes with identical topology.

## Overview

This project trains a neural network to predict facial shape key deltas from a source mesh and applies them to new meshes with the same vertex count and order. It supports:

- **ARKit 52 blendshapes** (jawOpen, mouthFunnel, eyeBlink_L, etc.)
- **Meta visemes** (viseme_aa, viseme_PP, etc.) for lip-sync
- **GLB/glTF2** format with morph target support
- **Blender** integration for import/export

## Project Structure

```
face-shapekey-transfer/
├── README.md
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── io_gltf.py         # GLB load/save with morph targets
│   ├── augment.py         # Data augmentation for training
│   ├── dataset.py         # PyTorch dataset
│   ├── model.py           # Neural network (MLP/GCN)
│   ├── losses.py          # Loss functions
│   ├── train.py           # Training script
│   ├── infer.py           # Inference script
│   └── blender_tools.py   # Blender integration
├── assets/
│   ├── arkit_52.txt       # ARKit blendshape names
│   └── meta_visemes.txt   # Viseme names
├── examples/
│   └── (place your GLB files here)
├── data/
│   └── npz/               # Generated training data
└── runs/
    └── (training outputs)
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.9+
- CUDA (optional, for GPU training)

### Install

```bash
# Clone or navigate to the project
cd face-shapekey-transfer

# Install dependencies
pip install -e .

# Or install manually
pip install numpy torch trimesh pygltflib tqdm scipy
```

## Quick Start

### 1. Prepare Source Data

Export your source face mesh from Blender as GLB with shape keys:

1. In Blender, select your mesh with shape keys
2. **File > Export > glTF 2.0 (.glb)**
3. Enable **Shape Keys** in export options
4. Save as `examples/source_face.glb`

### 2. Generate Training Data

```bash
python -m src.augment \
    --input_glb examples/source_face.glb \
    --output_dir data/npz \
    --n_samples 100 \
    --shape_names assets/arkit_52.txt
```

### 3. Train the Model

```bash
python -m src.train \
    --data_dir data/npz \
    --out_dir runs/run1 \
    --epochs 50 \
    --batch 1 \
    --lr 1e-3
```

### 4. Apply to New Mesh

```bash
python -m src.infer \
    --ckpt runs/run1/best.pt \
    --input_glb examples/target_face.glb \
    --output_glb output/target_with_shapes.glb \
    --shape_names assets/arkit_52.txt
```

### 5. Import in Blender

```bash
blender --background --python src/blender_tools.py -- \
    --input output/target_with_shapes.glb \
    --output output/final.blend \
    --format blend
```

## Detailed Usage

### Data Preparation

#### Exporting from Blender

1. Create or load your face mesh with shape keys
2. Ensure the mesh has a "Basis" shape key (neutral pose)
3. Name shape keys according to ARKit conventions (see `assets/arkit_52.txt`)
4. Export as GLB:
   - File > Export > glTF 2.0
   - Format: glTF Binary (.glb)
   - Include: **Mesh** only (uncheck Cameras, Lights)
   - Geometry: Enable **Shape Keys**
   - Animation: Disable all

#### Target Mesh Requirements

- **Same vertex count** as source mesh
- **Same vertex order** (topology must match exactly)
- Face indices should be identical

### Training Configuration

Key training parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 50 | Number of training epochs |
| `--lr` | 1e-3 | Learning rate |
| `--model` | mlp | Model type: `mlp` or `gcn` |
| `--hidden_dim` | 256 | Hidden layer dimension |
| `--w_lap` | 0.1 | Laplacian smoothness weight |
| `--w_edge` | 0.01 | Edge length preservation weight |

Example with custom settings:

```bash
python -m src.train \
    --data_dir data/npz \
    --out_dir runs/experiment1 \
    --epochs 100 \
    --model mlp \
    --hidden_dim 512 \
    --w_lap 0.2 \
    --lr 5e-4
```

### Model Architecture

Two architectures are available:

1. **MLP (default)**: Per-vertex MLP with global context
   - Fast, simple, works well for most cases
   - Uses vertex positions + Laplacian coordinates as input

2. **GCN**: Graph convolutional network
   - Better smoothness, slower
   - Propagates information along mesh edges

### Loss Functions

- **Data Loss**: MSE between predicted and target deltas
- **Laplacian Loss**: Encourages smooth predictions across edges
- **Edge Length Loss**: Preserves edge lengths, prevents shear

## Blender Integration

### Interactive Usage

In Blender's Python console:

```python
import sys
sys.path.append("/path/to/face-shapekey-transfer")

from src.blender_tools import import_glb_with_shapekeys, list_shape_keys

# Import GLB
mesh = import_glb_with_shapekeys("output/face_with_shapes.glb")

# List shape keys
print(list_shape_keys(mesh))

# Preview a shape key
from src.blender_tools import set_shape_key_value
set_shape_key_value(mesh, "jawOpen", 0.5)
```

### Command Line

```bash
# Import and convert to .blend
blender --background --python src/blender_tools.py -- \
    --input output/result.glb \
    --output output/result.blend \
    --format blend

# Export as FBX
blender --background --python src/blender_tools.py -- \
    --input output/result.glb \
    --output output/result.fbx \
    --format fbx
```

## Troubleshooting

### Vertex Order Mismatch

**Symptom**: Predicted shape keys look distorted or applied to wrong vertices.

**Solution**:
- Ensure source and target meshes were exported with the same modifier stack
- Don't apply subdivisions differently between meshes
- Use the `--reference_glb` flag in inference to verify topology

### Scale Issues

**Symptom**: Predicted deltas are too large or too small.

**Solution**:
- Ensure meshes are exported at the same scale
- Check normalization parameters in `runs/*/normalization.json`
- Try adjusting `--noise_scale` during augmentation

### Missing Shape Keys in Output

**Symptom**: Output GLB has no or fewer shape keys than expected.

**Solution**:
- Check the `--shape_names` file path
- Verify the model was trained with correct number of shape keys
- Inspect training metadata in `data/npz/metadata.npz`

### GPU Out of Memory

**Solution**:
- Reduce `--hidden_dim`
- Use `--model mlp` instead of `gcn`
- Reduce mesh vertex count before training

## API Reference

### io_gltf.py

```python
from src.io_gltf import load_glb, save_glb, MeshData

# Load GLB
mesh_data = load_glb("face.glb", shape_names_path="assets/arkit_52.txt")
print(mesh_data.vertices.shape)  # (N, 3)
print(mesh_data.morph_deltas.shape)  # (K, N, 3)

# Save GLB
save_glb("output.glb", mesh_data)
```

### model.py

```python
from src.model import create_model

model = create_model(
    n_shape_keys=52,
    model_type="mlp",
    hidden_dim=256,
)
```

## License

MIT License

## Acknowledgments

- ARKit Face Tracking specification by Apple
- Meta Lip Sync viseme specification
- PyTorch, trimesh, pygltflib communities


## 사용 순서:

1. 의존성 설치: pip install -e .
2. 학습 데이터 생성:
python -m src.augment --input_glb examples/source_face.glb --output_dir data/npz --n_samples 100
3. 모델 학습:
python -m src.train --data_dir data/npz --out_dir runs/run1 --epochs 50
4. 새 메시에 적용:
python -m src.infer --ckpt runs/run1/best.pt --input_glb examples/target_face.glb --output_glb output/result.glb
