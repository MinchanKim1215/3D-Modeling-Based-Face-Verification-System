import open3d as o3d
import numpy as np

# 1. 두 .ply 파일을 읽기
source = o3d.io.read_point_cloud("connelly.ply")
target = o3d.io.read_point_cloud("sejoon.ply")

# 2. 초기 정렬 (없다면 단위 행렬 사용)
trans_init = np.identity(4)
threshold = 0.05  # 최대 대응 거리

# 3. ICP 실행
reg_p2p = o3d.pipelines.registration.registration_icp(
    source, target, threshold, trans_init,
    o3d.pipelines.registration.TransformationEstimationPointToPoint()
)

# 4. RMS 출력
print("Transformation matrix:")
print(reg_p2p.transformation)
print("RMS Error:", reg_p2p.inlier_rmse)