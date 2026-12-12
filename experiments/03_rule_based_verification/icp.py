import open3d as o3d
import numpy as np

# 1. 메쉬 로드
source = o3d.io.read_point_cloud("sejoon/mesh.ply")
target = o3d.io.read_point_cloud("minchan/mesh.ply")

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

# 8. 수치 출력
print("▶ ICP Fitness:", reg_p2p.fitness)
print("▶ ICP RMSE:", reg_p2p.inlier_rmse)
