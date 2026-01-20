"""Blender integration tools for shape key management.

This module provides Blender Python scripts for:
1. Importing GLB files with morph targets
2. Creating/updating shape keys from morph targets
3. Exporting meshes with shape keys

Usage in Blender:
    1. Open Blender
    2. Go to Scripting workspace
    3. Open this file or paste the relevant function
    4. Run the script

Can also be run from command line:
    blender --background --python blender_tools.py -- --input file.glb --output out.blend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Check if running in Blender
try:
    import bpy
    import bmesh
    from mathutils import Vector
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
    print("Warning: Not running in Blender. Some functions will not work.")


def import_glb_with_shapekeys(
    filepath: str,
    collection_name: Optional[str] = None,
) -> Optional[object]:
    """Import a GLB file and set up shape keys.

    Args:
        filepath: Path to GLB file
        collection_name: Optional collection to put the object in

    Returns:
        The imported mesh object, or None if failed
    """
    if not IN_BLENDER:
        print("Error: This function requires Blender")
        return None

    filepath = str(filepath)

    # Import GLB
    bpy.ops.import_scene.gltf(filepath=filepath)

    # Find the imported mesh object
    imported_objs = [obj for obj in bpy.context.selected_objects if obj.type == 'MESH']

    if not imported_objs:
        print("Warning: No mesh objects found in imported GLB")
        return None

    mesh_obj = imported_objs[0]

    # Move to collection if specified
    if collection_name:
        # Create collection if it doesn't exist
        if collection_name not in bpy.data.collections:
            new_collection = bpy.data.collections.new(collection_name)
            bpy.context.scene.collection.children.link(new_collection)

        collection = bpy.data.collections[collection_name]

        # Unlink from current collections
        for col in mesh_obj.users_collection:
            col.objects.unlink(mesh_obj)

        # Link to target collection
        collection.objects.link(mesh_obj)

    print(f"Imported: {mesh_obj.name}")

    # Check for shape keys
    if mesh_obj.data.shape_keys:
        key_blocks = mesh_obj.data.shape_keys.key_blocks
        print(f"  Shape keys: {len(key_blocks)}")
        for key in key_blocks:
            print(f"    - {key.name}")
    else:
        print("  No shape keys found in imported mesh")

    return mesh_obj


def create_shape_keys_from_deltas(
    mesh_obj: object,
    deltas: List[Tuple[str, List[Tuple[float, float, float]]]],
) -> None:
    """Create shape keys from vertex delta data.

    Args:
        mesh_obj: Blender mesh object
        deltas: List of (name, vertex_deltas) tuples
            vertex_deltas is a list of (dx, dy, dz) for each vertex
    """
    if not IN_BLENDER:
        print("Error: This function requires Blender")
        return

    # Ensure we have a basis shape key
    if not mesh_obj.data.shape_keys:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)

    basis = mesh_obj.data.shape_keys.key_blocks["Basis"]
    n_verts = len(basis.data)

    for name, vertex_deltas in deltas:
        # Create new shape key
        shape_key = mesh_obj.shape_key_add(name=name, from_mix=False)

        # Apply deltas
        for i, (dx, dy, dz) in enumerate(vertex_deltas):
            if i < n_verts:
                base_co = basis.data[i].co
                shape_key.data[i].co = (
                    base_co.x + dx,
                    base_co.y + dy,
                    base_co.z + dz,
                )

        print(f"Created shape key: {name}")


def rename_shape_keys(
    mesh_obj: object,
    name_mapping: dict,
) -> None:
    """Rename shape keys according to a mapping.

    Args:
        mesh_obj: Blender mesh object
        name_mapping: Dict mapping old names to new names
    """
    if not IN_BLENDER:
        return

    if not mesh_obj.data.shape_keys:
        print("No shape keys to rename")
        return

    for key in mesh_obj.data.shape_keys.key_blocks:
        if key.name in name_mapping:
            old_name = key.name
            key.name = name_mapping[key.name]
            print(f"Renamed: {old_name} -> {key.name}")


def export_with_shapekeys(
    mesh_obj: object,
    filepath: str,
    format: str = "glb",
) -> None:
    """Export mesh with shape keys.

    Args:
        mesh_obj: Blender mesh object
        filepath: Output file path
        format: Export format ("glb", "gltf", "fbx", "blend")
    """
    if not IN_BLENDER:
        print("Error: This function requires Blender")
        return

    # Select only the target object
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    filepath = str(filepath)

    if format.lower() in ("glb", "gltf"):
        bpy.ops.export_scene.gltf(
            filepath=filepath,
            export_format='GLB' if format.lower() == 'glb' else 'GLTF_SEPARATE',
            use_selection=True,
            export_morph=True,
            export_morph_normal=False,
            export_morph_tangent=False,
        )
    elif format.lower() == "fbx":
        bpy.ops.export_scene.fbx(
            filepath=filepath,
            use_selection=True,
            add_leaf_bones=False,
            bake_anim=False,
        )
    elif format.lower() == "blend":
        # Save as .blend file
        bpy.ops.wm.save_as_mainfile(filepath=filepath)
    else:
        print(f"Unknown export format: {format}")
        return

    print(f"Exported to: {filepath}")


def list_shape_keys(mesh_obj: object) -> List[str]:
    """List all shape key names on a mesh.

    Args:
        mesh_obj: Blender mesh object

    Returns:
        List of shape key names
    """
    if not IN_BLENDER:
        return []

    if not mesh_obj.data.shape_keys:
        return []

    return [key.name for key in mesh_obj.data.shape_keys.key_blocks]


def set_shape_key_value(
    mesh_obj: object,
    shape_name: str,
    value: float,
) -> None:
    """Set a shape key's value.

    Args:
        mesh_obj: Blender mesh object
        shape_name: Name of the shape key
        value: Value between 0 and 1
    """
    if not IN_BLENDER:
        return

    if not mesh_obj.data.shape_keys:
        print("No shape keys on object")
        return

    if shape_name in mesh_obj.data.shape_keys.key_blocks:
        mesh_obj.data.shape_keys.key_blocks[shape_name].value = value
    else:
        print(f"Shape key not found: {shape_name}")


def verify_vertex_order(
    mesh_obj1: object,
    mesh_obj2: object,
    tolerance: float = 1e-5,
) -> Tuple[bool, str]:
    """Verify that two meshes have the same vertex order.

    Args:
        mesh_obj1: First mesh object
        mesh_obj2: Second mesh object
        tolerance: Position tolerance for comparison

    Returns:
        (match, message) tuple
    """
    if not IN_BLENDER:
        return False, "Not in Blender"

    verts1 = mesh_obj1.data.vertices
    verts2 = mesh_obj2.data.vertices

    if len(verts1) != len(verts2):
        return False, f"Vertex count mismatch: {len(verts1)} vs {len(verts2)}"

    # Sample some vertices to check order
    n_samples = min(100, len(verts1))
    import random
    indices = random.sample(range(len(verts1)), n_samples)

    mismatches = 0
    for i in indices:
        diff = (Vector(verts1[i].co) - Vector(verts2[i].co)).length
        if diff > tolerance:
            mismatches += 1

    if mismatches > 0:
        return False, f"{mismatches}/{n_samples} sampled vertices don't match positions"

    return True, "Vertex order appears to match"


# ============================================================
# Standalone Blender script functions
# ============================================================

def process_glb_file(
    input_path: str,
    output_path: Optional[str] = None,
    shape_names_file: Optional[str] = None,
    output_format: str = "glb",
) -> None:
    """Process a GLB file: import, optionally rename shape keys, and export.

    This is the main function for command-line usage.

    Args:
        input_path: Input GLB file
        output_path: Output file path (optional)
        shape_names_file: File with shape key names to apply
        output_format: Output format
    """
    if not IN_BLENDER:
        print("Error: This function requires Blender")
        return

    # Clear existing scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # Import
    print(f"Importing: {input_path}")
    mesh_obj = import_glb_with_shapekeys(input_path)

    if mesh_obj is None:
        print("Failed to import mesh")
        return

    # Rename shape keys if mapping file provided
    if shape_names_file:
        shape_names = []
        with open(shape_names_file, 'r') as f:
            shape_names = [line.strip() for line in f if line.strip()]

        if mesh_obj.data.shape_keys:
            keys = mesh_obj.data.shape_keys.key_blocks
            # Skip "Basis"
            morph_keys = [k for k in keys if k.name != "Basis"]

            if len(shape_names) == len(morph_keys):
                for key, new_name in zip(morph_keys, shape_names):
                    old_name = key.name
                    key.name = new_name
                    print(f"Renamed: {old_name} -> {new_name}")
            else:
                print(f"Warning: Name count ({len(shape_names)}) != shape key count ({len(morph_keys)})")

    # Export if output path provided
    if output_path:
        export_with_shapekeys(mesh_obj, output_path, output_format)

    print("Processing complete!")


def main_blender():
    """Entry point when running as Blender script."""
    if not IN_BLENDER:
        print("This script must be run from within Blender")
        print("Usage: blender --background --python blender_tools.py -- --input file.glb")
        return

    # Parse arguments after "--"
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Blender shape key tools")
    parser.add_argument("--input", required=True, help="Input GLB file")
    parser.add_argument("--output", help="Output file path")
    parser.add_argument("--shape_names", help="Shape names file")
    parser.add_argument("--format", default="glb",
                        choices=["glb", "gltf", "fbx", "blend"],
                        help="Output format")

    args = parser.parse_args(argv)

    process_glb_file(
        input_path=args.input,
        output_path=args.output,
        shape_names_file=args.shape_names,
        output_format=args.format,
    )


# ============================================================
# Example usage functions (for documentation)
# ============================================================

EXAMPLE_USAGE = """
# Example: Import GLB and list shape keys
import bpy
from src.blender_tools import import_glb_with_shapekeys, list_shape_keys

mesh = import_glb_with_shapekeys("output/face_with_shapes.glb")
print(list_shape_keys(mesh))

# Example: Set shape key values for preview
from src.blender_tools import set_shape_key_value

set_shape_key_value(mesh, "jawOpen", 0.5)
set_shape_key_value(mesh, "mouthSmile_L", 0.8)

# Example: Export to different format
from src.blender_tools import export_with_shapekeys

export_with_shapekeys(mesh, "output/face.fbx", format="fbx")

# Example: Command line usage
# blender --background --python src/blender_tools.py -- --input out.glb --output processed.glb --shape_names assets/arkit_52.txt
"""


if __name__ == "__main__":
    if IN_BLENDER:
        main_blender()
    else:
        print("Blender Tools for Shape Key Management")
        print("=" * 50)
        print("\nThis script should be run from within Blender.")
        print("\nUsage:")
        print("  blender --background --python blender_tools.py -- --input file.glb --output out.glb")
        print("\nOr import functions in Blender's Python console:")
        print(EXAMPLE_USAGE)
