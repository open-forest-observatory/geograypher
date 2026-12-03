from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pyvista as pv
from geopandas import GeoDataFrame
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from shapely import Polygon

from geograypher.cameras.cameras import PhotogrammetryCameraSet
from geograypher.constants import PATH_TYPE

CAM_HEIGHT = 10
CAM_DIST_FROM_CENTER = 10
CAM_PITCH = 225
CAM_INTRINSICS = {
    0: {"f": 4000, "cx": 0, "cy": 0, "image_width": 3000, "image_height": 2200}
}


def create_camera_poses(
    height=CAM_HEIGHT, dist_from_center=CAM_DIST_FROM_CENTER, pitch=CAM_PITCH
):
    """Create poses for one nadir camera above the origin and four oblique cameras, one on each
    side of the origin. The oblique cameras face horizontally toward the origin and are tilted down
    by the pitch. They aim exactly at the origin when pitch=225 and height == dist_from_center.

    Args:
        height (float, optional): Height of all cameras above the ground. Defaults to CAM_HEIGHT.
        dist_from_center (float, optional): Horizontal distance of the oblique cameras from the
            origin. Defaults to CAM_DIST_FROM_CENTER.
        pitch (float, optional): Pitch of the oblique cameras in degrees, in the "ZXY" euler
            convention used by `create_camera_set`. 180 points straight down. Defaults to CAM_PITCH.

    Returns:
        tuple: (r_vecs, t_vecs), each a tuple with one 3-element tuple per camera, in the order:
            nadir, +Y, +X, -X, -Y.
    """
    # Camera locations: nadir at the origin, then one oblique camera on each side
    t_vecs = (
        (0, 0, height),
        (0, dist_from_center, height),
        (dist_from_center, 0, height),
        (-dist_from_center, 0, height),
        (0, -dist_from_center, height),
    )
    # Rotations: the first angle is the yaw that turns each oblique camera toward the origin
    r_vecs = (
        (180, 180, 0),  # nadir
        (180, pitch, 0),  # oblique, at +Y
        (90, pitch, 0),  # oblique, at +X
        (270, pitch, 0),  # oblique, at -X
        (0, pitch, 0),  # oblique, at -Y
    )
    return r_vecs, t_vecs


# Example camera poses: one nadir camera and four oblique cameras
R_VECS, T_VECS = create_camera_poses()


def create_non_overlapping_points(
    n_points, distance_thresh=1, size=10, random_seed=None
):
    np.random.seed(random_seed)
    all_points = (np.random.rand(1, 2) - 0.5) * size
    while all_points.shape[0] < n_points:
        new_point = (np.random.rand(1, 2) - 0.5) * size

        dist_from_existing = cdist(new_point, all_points)
        if np.min(dist_from_existing) > distance_thresh:
            all_points = np.concatenate((all_points, new_point), axis=0)

    return all_points


def extract_polygon(mesh: pv.PolyData):
    xy_points = mesh.points[:, :2]
    hull = ConvexHull(xy_points)
    return Polygon(xy_points[hull.vertices])


def create_scene_mesh(
    box_centers=(),
    cylinder_centers=(),
    cone_centers=(),
    cylinder_radius=0.5,
    cone_radius=0.5,
    box_size=1 / np.sqrt(2.0),
    grid_size=(20, 20),
    add_ground=True,
    ground_resolution=200,
):
    box_meshes = []
    box_polygons = []
    ID = 0.0
    for x, y in box_centers:
        x_min = x - box_size / 2.0
        x_max = x + box_size / 2.0
        y_min = y - box_size / 2.0
        y_max = y + box_size / 2.0

        box = pv.Box((x_min, x_max, y_min, y_max, 0, box_size), quads=False)
        box["ID"] = np.full(box.n_cells, fill_value=ID)
        box_meshes.append(box)
        box_polygons.append(extract_polygon(box))
        ID += 1.0

    cylinder_meshes = []
    cylinder_polygons = []
    for x, y in cylinder_centers:
        cylinder = pv.Cylinder(
            (x, y, 0.5), direction=(0, 0, 1), radius=cylinder_radius, resolution=10
        ).triangulate()
        cylinder["ID"] = np.full(cylinder.n_cells, fill_value=ID)
        cylinder_meshes.append(cylinder)
        cylinder_polygons.append(extract_polygon(cylinder))
        ID += 1.0

    cone_meshes = []
    cone_polygons = []
    for x, y in cone_centers:
        cone = pv.Cone(
            (x, y, 0.5),
            direction=(0, 0, -1),
            radius=cone_radius,
            resolution=12,
        ).triangulate()
        cone["ID"] = np.full(cone.n_cells, fill_value=ID)
        cone_meshes.append(cone)
        cone_polygons.append(extract_polygon(cone))
        ID += 1.0

    merged_mesh = pv.merge(box_meshes + cylinder_meshes + cone_meshes)
    labels_gdf = GeoDataFrame(
        {
            "name": ["cube"] * len(box_meshes)
            + ["cylinder"] * len(cylinder_meshes)
            + ["cone"] * len(cone_meshes)
        },
        geometry=box_polygons + cylinder_polygons + cone_polygons,
    )

    if add_ground:
        # Add the ground plane
        object_points = merged_mesh.points[np.isclose(merged_mesh.points[:, 2], 0)]
        grid_size_x, grid_size_y = grid_size
        # Add the corner points of the ground plane
        grid = np.meshgrid(
            np.linspace(-grid_size_x / 2, grid_size_x / 2, num=ground_resolution),
            np.linspace(-grid_size_y / 2, grid_size_y / 2, num=ground_resolution),
        )
        grid = [x.flatten() for x in grid]
        ground_points = np.vstack(grid + [np.zeros_like(grid[0])]).T

        ground_points = pv.PolyData(ground_points)
        object_points = pv.PolyData(object_points)
        combined = object_points + ground_points
        # Triangulate between all the vertices
        ground_surf = (combined).delaunay_2d()
        # Set the ID to nan
        ground_surf["ID"] = np.full(ground_surf.n_cells, fill_value=np.nan)
        # Merge the ground plane with the other actors
        merged_mesh = merged_mesh + ground_surf
    return merged_mesh, labels_gdf


def create_camera_set(
    image_folder: PATH_TYPE,
    cam_intrinsics: Dict[int, Dict[str, float]] = CAM_INTRINSICS,
    r_vecs: Sequence[Tuple[float, float, float]] = R_VECS,
    t_vecs: Sequence[Tuple[float, float, float]] = T_VECS,
    local_to_epsg_4978_transform: np.ndarray = np.eye(4),
    lon_lats: Optional[Sequence[Tuple[float, float]]] = None,
) -> PhotogrammetryCameraSet:
    """Create a camera set from per-camera rotations and translations.

    Args:
        r_vecs: Per-camera rotations in degrees, using the "ZXY" euler convention.
        t_vecs: Per-camera translations in the local frame.
        cam_intrinsics (dict): Mapping from sensor ID to intrinsic parameters.
        image_folder (PATH_TYPE): Folder for the (not yet created) image files.
        local_to_epsg_4978_transform (np.ndarray, optional): 4x4 transform from the local frame to
            earth-centered, earth-fixed coordinates. Defaults to identity.
        lon_lats (list, optional): Per-camera (lon, lat) tuples. Required for operations that need
            geographic camera locations when the images do not have GPS EXIF data, such as chunked
            rendering. Defaults to None.
    """
    # Create 4x4 transforms
    cam_to_world_transforms = []
    for r_vec, t_vec in zip(r_vecs, t_vecs):
        r_mat = Rotation.from_euler("ZXY", r_vec, degrees=True).as_matrix()
        transform = np.eye(4)
        transform[:3, :3] = r_mat
        transform[:3, 3] = t_vec
        cam_to_world_transforms.append(transform)

    image_folder = Path(image_folder)
    image_folder.mkdir(exist_ok=True, parents=True)
    # Note that these files do not exist yet, but will be later created
    image_filenames = [
        Path(image_folder, f"img_{i:03d}.png")
        for i in range(len(cam_to_world_transforms))
    ]

    camera_set = PhotogrammetryCameraSet(
        cam_to_world_transforms=cam_to_world_transforms,
        intrinsic_params_per_sensor_type=cam_intrinsics,
        image_folder=image_folder,
        image_filenames=image_filenames,
        lon_lats=lon_lats,
        local_to_epsg_4978_transform=local_to_epsg_4978_transform,
    )

    return camera_set
