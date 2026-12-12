import numpy as np
import trimesh
import open3d as o3d
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean

# === [0] 경로 및 비교 대상 설정 ===
base_dir = "./"
model_a = "sejoon2"
model_b = "sejoon"

file1 = {
    "identity": f"{base_dir}/{model_a}/identity.npy",
    "kpt68": f"{base_dir}/{model_a}/kpt68.npy",
    "mesh_ply": f"{base_dir}/{model_a}/mesh.ply"
}
file2 = {
    "identity": f"{base_dir}/{model_b}/identity.npy",
    "kpt68": f"{base_dir}/{model_b}/kpt68.npy",
    "mesh_ply": f"{base_dir}/{model_b}/mesh.ply"
}

# === [1] 데이터 로딩 ===
identity_1 = np.load(file1["identity"])
identity_2 = np.load(file2["identity"])
kpt68_1 = np.load(file1["kpt68"])
kpt68_2 = np.load(file2["kpt68"])

# === [2] 유사도 계산 ===
cos_sim = cosine_similarity(identity_1.reshape(1, -1), identity_2.reshape(1, -1))[0, 0]
euclid_dist = euclidean(identity_1, identity_2)
landmark_dist = np.linalg.norm(kpt68_1 - kpt68_2, axis=1).mean()

# === [3] ICP 계산 ===
source = o3d.io.read_point_cloud(file1["mesh_ply"])
target = o3d.io.read_point_cloud(file2["mesh_ply"])
voxel_size = 2.0
source_down = source.voxel_down_sample(voxel_size)
target_down = target.voxel_down_sample(voxel_size)

threshold = 5.0
trans_init = np.eye(4)
reg_p2p = o3d.pipelines.registration.registration_icp(
    source_down, target_down, threshold, trans_init,
    o3d.pipelines.registration.TransformationEstimationPointToPoint()
)
icp_fitness = reg_p2p.fitness
icp_rmse = reg_p2p.inlier_rmse

# === [4] 정규화 및 모델 로딩 ===
scaler = joblib.load("feature_scaler.pkl")     # 정규화 모델
model = joblib.load("face_classifier.pkl")      # 랜덤포레스트 모델

X_input = np.array([[cos_sim, euclid_dist, landmark_dist, icp_fitness, icp_rmse]])
X_scaled = scaler.transform(X_input)

# === [5] 예측 ===
prediction = model.predict(X_scaled)[0]
proba = model.predict_proba(X_scaled)[0]

# === [6] 출력 ===
print("[비교 결과 요약]")
print(f"- 코사인 유사도         : {cos_sim:.4f}")
print(f"- 유클리드 거리          : {euclid_dist:.4f}")
print(f"- 평균 랜드마크 거리     : {landmark_dist:.4f}")
print(f"- ICP Fitness            : {icp_fitness:.4f}")
print(f"- ICP RMSE               : {icp_rmse:.4f}")

print("\n[모델 판별 결과 (정규화 기반)]")
print(f"=> 동일 인물일 확률: {proba[1]*100:.2f}%")
print(f"=> 최종 판별: {'동일 인물' if prediction == 1 else '다른 인물'}")