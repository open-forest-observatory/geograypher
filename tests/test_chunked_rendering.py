"""
Tests for chunked rendering (TexturedPhotogrammetryMeshChunked), using the synthetic scene from
examples/concept_figure.ipynb.

Chunked rendering clusters cameras by longitude/latitude and crops the mesh around each cluster, so
the synthetic scene is placed at a real location on the earth: it is built in a local east-north-up
(ENU) frame, and that frame is mapped to earth-centered, earth-fixed (ECEF) coordinates.
"""

import gc
import sys
from pathlib import Path

import numpy as np
import pyproj
import pytest
from pyvista.plotting import plotter as pv_plotter

from geograypher.constants import EARTH_CENTERED_EARTH_FIXED_CRS
from geograypher.meshes.derived_meshes import TexturedPhotogrammetryMeshChunked
from geograypher.meshes.meshes import TexturedPhotogrammetryMesh
from geograypher.utils.example_data import (
    create_camera_set,
    create_non_overlapping_points,
    create_scene_mesh,
    R_VECS,
    T_VECS,
    CAM_INTRINSICS,
)

# Scene parameters, matching examples/concept_figure.ipynb
N_BOXES = 5
N_CYLINDERS = 5
N_CONES = 5
MAP_RANDOM_SEED = 42
GROUND_RESOLUTION = 200
IDS_TO_LABELS = {0: "cone", 1: "cube", 2: "cylinder"}

# The ground plane is larger than in the notebook so that each chunk is a strict subset of the mesh.
# The buffer is large enough that every chunk still contains everything its cameras can see, so
# chunked and non-chunked rendering should produce the same images.
GROUND_SIZE = (100, 100)
BUFFER_DIST_METERS = 40
# Allowed fraction of pixels that differ between chunked and normal renders, from edge ties
MAX_MISMATCHED_PIXEL_FRACTION = 1e-4

# Where the scene is placed on the earth
ORIGIN_LON_DEG = -121.75
ORIGIN_LAT_DEG = 38.54
ORIGIN_HEIGHT_M = 15.0


def local_ENU_to_ECEF_transform(lon_deg, lat_deg, height_m):
    """4x4 rigid transform from a local east-north-up frame at the given location to ECEF."""
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    # Columns are the east, north, and up axes expressed in ECEF
    rotation = np.array(
        [
            [-np.sin(lon), -np.sin(lat) * np.cos(lon), np.cos(lat) * np.cos(lon)],
            [np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat) * np.sin(lon)],
            [0, np.cos(lat), np.sin(lat)],
        ]
    )
    origin = pyproj.Transformer.from_crs(
        "EPSG:4326", EARTH_CENTERED_EARTH_FIXED_CRS, always_xy=True
    ).transform(lon_deg, lat_deg, height_m)

    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = origin
    return transform


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Build the concept-figure scene, georeferenced, along with its five cameras."""
    local_to_ECEF = local_ENU_to_ECEF_transform(
        ORIGIN_LON_DEG, ORIGIN_LAT_DEG, ORIGIN_HEIGHT_M
    )

    points = create_non_overlapping_points(
        n_points=(N_BOXES + N_CYLINDERS + N_CONES), random_seed=MAP_RANDOM_SEED
    )
    mesh, labels_gdf = create_scene_mesh(
        box_centers=points[:N_BOXES],
        cylinder_centers=points[N_BOXES : (N_BOXES + N_CYLINDERS)],
        cone_centers=points[(N_BOXES + N_CYLINDERS) :],
        add_ground=True,
        grid_size=GROUND_SIZE,
        ground_resolution=GROUND_RESOLUTION,
    )

    # Per-face class labels, as in the notebook. Ground faces are left unlabeled.
    labels_per_face = np.full((mesh.n_cells, 1), fill_value="", dtype=object)
    for ID, name in zip(labels_gdf.index, labels_gdf["name"]):
        labels_per_face[mesh["ID"] == ID] = name

    # Move the mesh from the local frame to ECEF. Do this in float64, since float32 cannot
    # represent ECEF coordinates (~6e6 m) with sub-meter precision.
    local_points = np.asarray(mesh.points, dtype=np.float64)
    homogeneous = np.hstack((local_points, np.ones((len(local_points), 1))))
    mesh.points = (homogeneous @ local_to_ECEF.T)[:, :3]

    # Chunking clusters cameras by lon/lat. The images don't exist, so there is no EXIF to read the
    # location from; compute it from the camera position instead.
    ECEF_to_lon_lat = pyproj.Transformer.from_crs(
        EARTH_CENTERED_EARTH_FIXED_CRS, "EPSG:4326", always_xy=True
    )
    lon_lats = []
    for t_vec in T_VECS:
        x, y, z, _ = local_to_ECEF @ np.array([*t_vec, 1.0])
        lon, lat, _ = ECEF_to_lon_lat.transform(x, y, z)
        lon_lats.append((lon, lat))

    camera_set = create_camera_set(
        r_vecs=R_VECS,
        t_vecs=T_VECS,
        cam_intrinsics=CAM_INTRINSICS,
        image_folder=Path(tmp_path_factory.mktemp("images")),
        local_to_epsg_4978_transform=local_to_ECEF,
        lon_lats=lon_lats,
    )

    return mesh, labels_per_face, camera_set


def make_labeled_mesh(mesh_class, mesh, labels_per_face):
    return mesh_class(
        mesh.copy(),
        input_CRS=EARTH_CENTERED_EARTH_FIXED_CRS,
        texture=labels_per_face,
        IDs_to_labels=IDS_TO_LABELS,
    )


def renders_by_image(render_gen):
    """Map image filename -> render, since chunked rendering yields cameras grouped by chunk."""
    return {
        str(camera.get_image_filename()): np.asarray(render)
        for render, camera in render_gen
    }


@pytest.mark.parametrize("n_clusters", [2, 5])
def test_chunked_rendering_matches_normal_rendering(scene, n_clusters):
    mesh, labels_per_face, camera_set = scene

    normal_mesh = make_labeled_mesh(TexturedPhotogrammetryMesh, mesh, labels_per_face)
    chunked_mesh = make_labeled_mesh(
        TexturedPhotogrammetryMeshChunked, mesh, labels_per_face
    )

    # Sanity check: every chunk is cropped, but none is empty, so this exercises cropping and
    # mapping between the sub-meshes and the full mesh
    chunk_face_counts = [
        sub_mesh.pyvista_mesh.n_cells
        for sub_mesh, _, _ in chunked_mesh.get_mesh_chunks_for_cameras(
            camera_set,
            n_clusters=n_clusters,
            buffer_dist_meters=BUFFER_DIST_METERS,
            include_texture=True,
        )
    ]
    assert len(chunk_face_counts) == n_clusters
    assert all(0 < n < normal_mesh.pyvista_mesh.n_cells for n in chunk_face_counts)

    render_kwargs = dict(
        render_img_scale=0.25, return_camera=True, apply_distortion=False
    )
    normal_renders = renders_by_image(
        normal_mesh.render_flat(camera_set, **render_kwargs)
    )
    chunked_renders = renders_by_image(
        chunked_mesh.render_flat(
            camera_set,
            n_clusters=n_clusters,
            buffer_dist_meters=BUFFER_DIST_METERS,
            **render_kwargs,
        )
    )

    # Every camera is rendered exactly once
    assert set(chunked_renders) == set(normal_renders)
    assert len(normal_renders) == len(camera_set)

    for image_filename, normal_render in normal_renders.items():
        chunked_render = chunked_renders[image_filename]
        assert chunked_render.shape == normal_render.shape
        # The scene should actually be visible, and contain labeled objects, not just background
        assert np.isfinite(normal_render).any()
        # Same class (or no class) at every pixel. Cropping changes the order of the faces, which can
        # change which face wins a pixel that falls exactly on a shared edge, so allow a handful of
        # mismatched pixels. A missing or misaligned chunk would differ by thousands.
        same = (chunked_render == normal_render) | (
            np.isnan(chunked_render) & np.isnan(normal_render)
        )
        mismatch_fraction = 1 - np.mean(same)
        assert (
            mismatch_fraction < MAX_MISMATCHED_PIXEL_FRACTION
        ), f"{image_filename}: {mismatch_fraction:.2e} of pixels differ"


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Reads memory usage from /proc"
)
def test_chunked_rendering_does_not_leak_memory(scene):
    mesh, labels_per_face, camera_set = scene

    def rss_mb():
        with open("/proc/self/status") as f:
            line = next(l for l in f if l.startswith("VmRSS:"))
        return int(line.split()[1]) / 1024

    chunked_mesh = make_labeled_mesh(
        TexturedPhotogrammetryMeshChunked, mesh, labels_per_face
    )

    gc.collect()
    n_plotters_before = len(pv_plotter._ALL_PLOTTERS)

    # One cluster per camera, so every render is a new chunk. Render at full resolution so that a
    # leaked plotter (with its render window and framebuffer) is large enough to measure.
    rss_after_each_chunk = []
    for _ in chunked_mesh.render_flat(
        camera_set,
        n_clusters=len(camera_set),
        buffer_dist_meters=BUFFER_DIST_METERS,
        return_camera=True,
        apply_distortion=False,
    ):
        gc.collect()
        rss_after_each_chunk.append(rss_mb())

    assert len(rss_after_each_chunk) == len(camera_set)

    # Each chunk should reuse the parent mesh's plotter rather than creating a new one. pyvista
    # keeps every plotter alive in this registry until it is closed.
    assert len(pv_plotter._ALL_PLOTTERS) == n_plotters_before

    # Memory should level off once the first chunk has allocated the render buffers. A leaked
    # full-resolution plotter costs roughly 200 MB per chunk.
    growth_mb = rss_after_each_chunk[-1] - rss_after_each_chunk[0]
    assert growth_mb < 20, (
        f"Memory grew by {growth_mb:.0f} MB over {len(camera_set) - 1} chunks: "
        + ", ".join(f"{m:.0f}" for m in rss_after_each_chunk)
    )
