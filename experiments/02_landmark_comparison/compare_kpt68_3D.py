import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

### ========== 데이터 로딩 함수 ==========

def load_keypoints(path):
    kpts = np.load(path)
    if kpts.shape[0] == 1 and kpts.shape[1:] == (68, 3):
        kpts = kpts[0]  # (1, 68, 3) → (68, 3)
    if kpts.shape != (68, 3):
        raise ValueError(f"Unexpected shape: {kpts.shape}")
    return kpts

### ========== 전처리 및 비교 함수 ==========

def normalize_kpts(kpts):
    """중심 이동 및 눈 사이 거리로 정규화"""
    center = kpts[30]  # 코 중심
    kpts_centered = kpts - center
    eye_distance = np.linalg.norm(kpts[36] - kpts[45])  # 양쪽 눈 거리
    if eye_distance == 0:
        raise ValueError("눈 사이 거리 0 — 정규화 불가")
    return kpts_centered / eye_distance

def compute_similarity(kpt1, kpt2):
    """정규화 후 유클리드 거리 기반 유사도 계산 (3D)"""
    kpt1_n = normalize_kpts(kpt1)
    kpt2_n = normalize_kpts(kpt2)
    distances = np.linalg.norm(kpt1_n - kpt2_n, axis=1)
    avg_distance = np.mean(distances)
    similarity = np.exp(-avg_distance)  # 거리 → 유사도 (0~1)
    return similarity, avg_distance

### ========== 2D 시각화 함수 ==========

def plot_side_by_side(ref_kpts, input_kpts):
    ref_2d = ref_kpts[:, :2]
    input_2d = input_kpts[:, :2]

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].scatter(ref_2d[:, 0], -ref_2d[:, 1], c='blue')
    axs[0].set_title("Reference")
    axs[0].axis('equal'); axs[0].grid(True)

    axs[1].scatter(input_2d[:, 0], -input_2d[:, 1], c='red')
    axs[1].set_title("Input")
    axs[1].axis('equal'); axs[1].grid(True)

    plt.tight_layout()
    plt.show()

def plot_overlay_comparison(ref_kpts, input_kpts):
    ref = ref_kpts[:, :2]
    inp = input_kpts[:, :2]

    plt.figure(figsize=(6, 6))
    for i in range(len(ref)):
        plt.plot([ref[i, 0], inp[i, 0]], [-ref[i, 1], -inp[i, 1]], 'k-', linewidth=0.5)
    plt.scatter(ref[:, 0], -ref[:, 1], c='blue', label='Reference')
    plt.scatter(inp[:, 0], -inp[:, 1], c='red', label='Input')
    plt.title("Overlay Comparison of Landmarks")
    plt.legend()
    plt.axis('equal'); plt.grid(True)
    plt.show()

def plot_difference_heatmap(ref_kpts, input_kpts):
    ref = ref_kpts[:, :2]
    inp = input_kpts[:, :2]
    diffs = np.linalg.norm(ref - inp, axis=1)

    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(ref[:, 0], -ref[:, 1], c=diffs, cmap='hot', s=40)
    plt.colorbar(scatter, label="Difference Magnitude")
    plt.title("Landmark-wise Difference Heatmap")
    plt.axis('equal'); plt.grid(True)
    plt.show()

### ========== 3D 시각화 함수 ==========

def plot_3d_landmarks(kpts, title="3D Landmarks", color='blue'):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(kpts[:, 0], kpts[:, 1], kpts[:, 2], c=color, s=40)
    for i, (x, y, z) in enumerate(kpts):
        ax.text(x, y, z, str(i), fontsize=6)
    ax.set_title(title)
    ax.view_init(elev=15, azim=45)
    plt.show()

def plot_3d_overlay(ref_kpts, input_kpts):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(ref_kpts[:, 0], ref_kpts[:, 1], ref_kpts[:, 2], c='blue', label='Reference', s=30)
    ax.scatter(input_kpts[:, 0], input_kpts[:, 1], input_kpts[:, 2], c='red', label='Input', s=30)

    for i in range(len(ref_kpts)):
        xs = [ref_kpts[i, 0], input_kpts[i, 0]]
        ys = [ref_kpts[i, 1], input_kpts[i, 1]]
        zs = [ref_kpts[i, 2], input_kpts[i, 2]]
        ax.plot(xs, ys, zs, 'k-', linewidth=0.5)

    ax.set_title("3D Overlay Comparison")
    ax.view_init(elev=15, azim=45)
    ax.legend()
    plt.show()

### ========== 메인 실행 ==========

if __name__ == "__main__":
    ref_path = "ref_kpt68.npy"
    input_path = "input_kpt68.npy"

    ref_kpt = load_keypoints(ref_path)
    input_kpt = load_keypoints(input_path)

    score, distance = compute_similarity(ref_kpt, input_kpt)
    print(f"\n[Similarity Score] {score:.4f} (1.0=완전 동일)")
    print(f"[Average Point Distance] {distance:.4f}")

    # 2D 시각화
   # plot_side_by_side(ref_kpt, input_kpt)
    #plot_overlay_comparison(ref_kpt, input_kpt)
    #plot_difference_heatmap(ref_kpt, input_kpt)

    # 3D 시각화
    plot_3d_landmarks(ref_kpt, title="Reference 3D Landmarks", color='blue')
    plot_3d_landmarks(input_kpt, title="Input 3D Landmarks", color='red')
    plot_3d_overlay(ref_kpt, input_kpt)