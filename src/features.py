"""Pairwise features between two MICA reconstructions.

Each MICA output folder holds:
    identity.npy  300-d identity code predicted from the ArcFace embedding
    kpt68.npy     68 3D facial landmarks on the FLAME mesh
    mesh.ply      reconstructed FLAME head mesh

The same function is used to build the training set and at inference time,
so the classifier always sees features computed the same way.
"""

from pathlib import Path

import numpy as np

FEATURES = ["cos_sim", "identity_dist", "landmark_dist", "icp_fitness", "icp_rmse"]

VOXEL_SIZE = 2.0      # point-cloud down-sampling before ICP
ICP_THRESHOLD = 5.0   # max correspondence distance for point-to-point ICP


def _load_landmarks(path: Path) -> np.ndarray:
    kpt = np.load(path)
    if kpt.ndim == 3 and kpt.shape[0] == 1:   # (1, 68, 3) -> (68, 3)
        kpt = kpt[0]
    return kpt


def _normalize_landmarks(kpt: np.ndarray) -> np.ndarray:
    """Center on the nose tip (30) and scale by the outer-eye distance (36-45)."""
    center = kpt[30]
    scale = np.linalg.norm(kpt[36] - kpt[45])
    return (kpt - center) / scale


def _icp(source_ply: Path, target_ply: Path) -> tuple[float, float]:
    import open3d as o3d   # imported here so training does not need Open3D

    source = o3d.io.read_point_cloud(str(source_ply)).voxel_down_sample(VOXEL_SIZE)
    target = o3d.io.read_point_cloud(str(target_ply)).voxel_down_sample(VOXEL_SIZE)
    if len(source.points) == 0 or len(target.points) == 0:
        raise ValueError(f"empty point cloud: {source_ply} or {target_ply}")
    reg = o3d.pipelines.registration.registration_icp(
        source, target, ICP_THRESHOLD, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    return float(reg.fitness), float(reg.inlier_rmse)


def pair_features(dir_a: str | Path, dir_b: str | Path) -> dict[str, float]:
    """Return the five similarity features between two MICA output folders."""
    a, b = Path(dir_a), Path(dir_b)

    id_a, id_b = np.load(a / "identity.npy").ravel(), np.load(b / "identity.npy").ravel()
    cos_sim = float(id_a @ id_b / (np.linalg.norm(id_a) * np.linalg.norm(id_b)))
    identity_dist = float(np.linalg.norm(id_a - id_b))

    kpt_a = _normalize_landmarks(_load_landmarks(a / "kpt68.npy"))
    kpt_b = _normalize_landmarks(_load_landmarks(b / "kpt68.npy"))
    landmark_dist = float(np.linalg.norm(kpt_a - kpt_b, axis=1).mean())

    icp_fitness, icp_rmse = _icp(a / "mesh.ply", b / "mesh.ply")

    return {
        "cos_sim": cos_sim,
        "identity_dist": identity_dist,
        "landmark_dist": landmark_dist,
        "icp_fitness": icp_fitness,
        "icp_rmse": icp_rmse,
    }
