# main.py

import os
import numpy as np
import open3d as o3d
import csv
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations
from collections import defaultdict
import random

def load_identity(name):
    return np.load(f"output/{name}/identity.npy")

def safe_load_kpt(path):
    kpt = np.load(path)
    if len(kpt.shape) == 3 and kpt.shape[0] == 1:
        kpt = kpt[0]  # (1, 68, 3) → (68, 3)
    return kpt

def load_kpt(name):
    return safe_load_kpt(f"output/{name}/kpt68.npy")

def load_mesh(name):
    return o3d.io.read_triangle_mesh(f"output/{name}/mesh.ply")

def compare_identity(folder1, folder2):
    id1 = load_identity(folder1)
    id2 = load_identity(folder2)
    cos_sim = float(cosine_similarity([id1], [id2])[0][0])
    euclid = float(np.linalg.norm(id1 - id2))
    return cos_sim, euclid

def normalize_kpt(kpt):
    center = kpt[30]
    scale = np.linalg.norm(kpt[36] - kpt[45])
    return (kpt - center) / scale

def compare_landmarks(folder1, folder2):
    kpt1 = normalize_kpt(load_kpt(folder1))
    kpt2 = normalize_kpt(load_kpt(folder2))
    return float(np.mean(np.linalg.norm(kpt1 - kpt2, axis=1)))

def compare_mesh_icp(folder1, folder2):
    try:
        source = o3d.io.read_point_cloud(f"output/{folder1}/mesh.ply")
        target = o3d.io.read_point_cloud(f"output/{folder2}/mesh.ply")

        if len(source.points) == 0 or len(target.points) == 0:
            return None, None

        # 다운샘플링
        voxel_size = 2.0
        source_down = source.voxel_down_sample(voxel_size=voxel_size)
        target_down = target.voxel_down_sample(voxel_size=voxel_size)

        # ICP 정합
        threshold = 5.0
        trans_init = np.eye(4)
        reg = o3d.pipelines.registration.registration_icp(
            source_down, target_down, threshold, trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        return float(reg.fitness), float(reg.inlier_rmse)

    except Exception as e:
        print(f"❌ ICP 실패: {folder1} vs {folder2} → {e}")
        return None, None

def generate_comparison_list(output_dir):
    all_dirs = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
    identity_groups = defaultdict(list)
    for name in all_dirs:
        identity_key = "_".join(name.split("_")[:2])
        identity_groups[identity_key].append(name)

    positive_pairs = []
    negative_pairs = []

    for group in identity_groups.values():
        if len(group) >= 2:
            positive_pairs.extend(list(combinations(group, 2)))

    identities = list(identity_groups.values())
    while len(negative_pairs) < len(positive_pairs):
        a, b = random.sample(identities, 2)
        f1 = random.choice(a)
        f2 = random.choice(b)
        negative_pairs.append((f1, f2))

    return [(a, b, 1) for a, b in positive_pairs] + [(a, b, 0) for a, b in negative_pairs]

def generate_csv_from_mica_output(output_dir, csv_path):
    comparison_list = generate_comparison_list(output_dir)

    with open(csv_path, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["cos_sim", "identity_dist", "landmark_dist", "icp_fitness", "icp_rmse", "label"])

        for folder1, folder2, label in comparison_list:
            try:
                cos_sim, identity_dist = compare_identity(folder1, folder2)
                landmark_dist = compare_landmarks(folder1, folder2)
                icp_fitness, icp_rmse = compare_mesh_icp(folder1, folder2)

                writer.writerow([cos_sim, identity_dist, landmark_dist, icp_fitness, icp_rmse, label])
                print(f"✅ {folder1} vs {folder2} → 기록 완료")
            except Exception as e:
                print(f"❌ {folder1} vs {folder2} → 오류 발생: {e}")

# 실행
generate_csv_from_mica_output("output", "face_comparison_dataset.csv")