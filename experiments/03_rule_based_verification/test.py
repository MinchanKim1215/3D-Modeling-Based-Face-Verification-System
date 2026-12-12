import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean
import open3d as o3d
# 파일 경로 설정
base_dir = "./"
model_a = "sejoon2"
model_b = "sejoon"
file1 = {
    "identity": f"{base_dir}/{model_a}/identity.npy",
    "kpt68": f"{base_dir}/{model_a}/kpt68.npy",
    "kpt7": f"{base_dir}/{model_a}/kpt7.npy",
    "mesh": f"{base_dir}/{model_a}/mesh.obj"
}
file2 = {
    "identity": f"{base_dir}/{model_b}/identity.npy",
    "kpt68": f"{base_dir}/{model_b}/kpt68.npy",
    "kpt7": f"{base_dir}/{model_b}/kpt7.npy",
    "mesh": f"{base_dir}/{model_b}/mesh.obj"
}

# 데이터 로드
identity_1 = np.load(file1["identity"])
identity_2 = np.load(file2["identity"])
kpt68_1 = np.load(file1["kpt68"])
kpt68_2 = np.load(file2["kpt68"])
kpt7_1 = np.load(file1["kpt7"])
kpt7_2 = np.load(file2["kpt7"])
mesh_1 = trimesh.load(file1["mesh"])
mesh_2 = trimesh.load(file2["mesh"])

# 3D 시각화
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 메쉬 시각화
ax.plot_trisurf(mesh_1.vertices[:, 0], mesh_1.vertices[:, 1], mesh_1.faces, mesh_1.vertices[:, 2], color='skyblue', alpha=0.4)
ax.plot_trisurf(mesh_2.vertices[:, 0], mesh_2.vertices[:, 1], mesh_2.faces, mesh_2.vertices[:, 2], color='orange', alpha=0.4)

# 랜드마크 시각화
ax.scatter(kpt68_1[:, 0], kpt68_1[:, 1], kpt68_1[:, 2], color='red', s=10, label='kpt68 - 기준')
ax.scatter(kpt7_1[:, 0], kpt7_1[:, 1], kpt7_1[:, 2], color='green', s=30, label='kpt7 - 기준')
ax.scatter(kpt68_2[:, 0], kpt68_2[:, 1], kpt68_2[:, 2], color='darkred', s=10, label='kpt68 - 비교')
ax.scatter(kpt7_2[:, 0], kpt7_2[:, 1], kpt7_2[:, 2], color='darkgreen', s=30, label='kpt7 - 비교')

ax.set_title("3D Mesh + Landmarks Comparison")
ax.legend()
plt.tight_layout()
plt.show()

# 유사도 계산
cos_sim = cosine_similarity(identity_1.reshape(1, -1), identity_2.reshape(1, -1))[0, 0]
euclid_dist = euclidean(identity_1, identity_2)
landmark_dist = np.linalg.norm(kpt68_1 - kpt68_2, axis=1).mean()

# ICP 시작
# 1. 메쉬 로드
mesh_path_a = f"{base_dir}/{model_a}/mesh.ply"
mesh_path_b = f"{base_dir}/{model_b}/mesh.ply"

source = o3d.io.read_point_cloud(mesh_path_a)
target = o3d.io.read_point_cloud(mesh_path_b)

# 2. 다운샘플링
voxel_size = 2.0
source_down = source.voxel_down_sample(voxel_size=voxel_size)
target_down = target.voxel_down_sample(voxel_size=voxel_size)

# 3. ICP 정합
threshold = 5.0
trans_init = np.eye(4)
reg_p2p = o3d.pipelines.registration.registration_icp(
    source_down, target_down, threshold, trans_init,
    o3d.pipelines.registration.TransformationEstimationPointToPoint()
)

# 4. 정렬된 source 적용
source_down.transform(reg_p2p.transformation)

# 5. 거리 계산: source → target 최근접점까지 거리
distances = source_down.compute_point_cloud_distance(target_down)
distances = np.asarray(distances)

# 6. 색상 매핑
colors = np.zeros((len(distances), 3))
colors[:, 1] = 1.0  # 기본은 초록색
colors[distances > 2.0] = [1.0, 0.0, 0.0]  # 거리 2.0mm 이상이면 빨간색
source_down.colors = o3d.utility.Vector3dVector(colors)
target_down.paint_uniform_color([0.7, 0.7, 0.7])  # 기준 얼굴은 회색

# 7. 시각화
o3d.visualization.draw_geometries([source_down, target_down])
#ICP 종료

# 결과 출력
print("[MICA 비교 결과 요약]")
print(f"\nidentity.npy 특징 벡터 비교")
print(f"  - 코사인 유사도: {cos_sim:.3f}") 
print(f"    → 1.0에 가까울수록 동일 인물 가능성 ↑")
print(f"    → 0.80 이상 동일 인물로 간주")
print(f"  - 유클리드 거리: {euclid_dist:.3f}")
print(f"    → 0에 가까울수록 유사 / 6 이하 동일 인물 가능성 ↑")

print(f"\nkpt68.npy 평균 landmark 거리")
print(f"  - 평균 거리: {landmark_dist:.2f}")
print(f"    → 0에 가까울수록 유사 / 15 이하 동일 인물 가능성 ↑") # 중요한 특징점 7개로만 하는 kpt7을 잘 이용해봐도 좋을듯

# 8. ICP 수치 출력
print("\n ICP Fitness:", reg_p2p.fitness)
print(" ICP RMSE:", reg_p2p.inlier_rmse)

# 최종 판단
print("\n[최종 판단]")
if cos_sim >= 0.80 and euclid_dist <= 6 and landmark_dist <= 17 and reg_p2p.fitness >= 0.7 and reg_p2p.inlier_rmse <= 2:  # ICP 결과 값 포함 시킴
    print("→ 동일 인물일 가능성이 매우 높습니다.")
else:
    print("→ 다른 인물일 가능성이 높습니다.")