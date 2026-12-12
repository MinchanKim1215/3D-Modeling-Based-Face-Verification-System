import numpy as np
import matplotlib.pyplot as plt

def load_keypoints(path):
    kpts = np.load(path)
    if kpts.shape[0] == 1 and kpts.shape[1:] == (68, 3):
        kpts = kpts[0]  # (1, 68, 3) → (68, 3)
    if kpts.shape != (68, 3):
        raise ValueError(f"Unexpected shape: {kpts.shape}")
    return kpts

def normalize_kpts(kpts):
    """중심 이동 + 스케일 보정"""
    center = kpts[30]  # 보통 코 중심
    kpts_centered = kpts - center
    eye_distance = np.linalg.norm(kpts[36] - kpts[45])  # 왼눈-오른눈 거리
    if eye_distance == 0:
        raise ValueError("눈 사이 거리 0 — 잘못된 입력")
    return kpts_centered / eye_distance

def compute_similarity(kpt1, kpt2):
    """정규화된 두 키포인트 배열 간 평균 거리 → 유사도"""
    kpt1_n = normalize_kpts(kpt1)
    kpt2_n = normalize_kpts(kpt2)
    distances = np.linalg.norm(kpt1_n - kpt2_n, axis=1)  # 각 포인트 거리
    avg_distance = np.mean(distances)
    similarity = np.exp(-avg_distance)  # 거리 -> 유사도 (0~1)
    return similarity, avg_distance

def plot_2d_landmarks(kpts, title="Landmarks"):
    """XY 평면상 랜드마크 시각화 (Z축은 무시)"""
    kpts_2d = kpts[:, :2]
    plt.figure(figsize=(5, 5))
    plt.scatter(kpts_2d[:, 0], -kpts_2d[:, 1], c='blue', marker='o')
    for i, (x, y) in enumerate(kpts_2d):
        plt.text(x, -y, str(i), fontsize=7)
    plt.title(title)
    plt.axis('equal')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    # 예시 경로
    ref_path = "ref_kpt68.npy"
    input_path = "input_kpt68.npy"

    ref_kpt = load_keypoints(ref_path)
    input_kpt = load_keypoints(input_path)

    score, distance = compute_similarity(ref_kpt, input_kpt)
    print(f"\n[Similarity Score] {score:.4f} (Lower distance = better match)")
    print(f"[Average Point Distance] {distance:.4f}")

    # (선택) 시각화
    plot_2d_landmarks(ref_kpt, title="Reference Landmarks")
    plot_2d_landmarks(input_kpt, title="Input Landmarks")

