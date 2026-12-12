# 3D 모델링 기반 얼굴 대조 시스템

**Face verification from single-image 3D face reconstruction (MICA) and geometric similarity features**

명지대학교 정보통신공학과 캡스톤디자인 I (2025년 1학기) · 팀 "졸업이 무서워": 박세준, 김민찬

사진 한 장에서 3D 얼굴을 복원하고, 두 얼굴의 **identity 임베딩 유사도, 3D 랜드마크 거리, 메시 정합 오차**를 특징으로 랜덤 포레스트가 동일 인물 여부를 판별합니다. 웹캠 얼굴 검출부터 3D 복원, 판별까지 한 번에 실행됩니다.

## 파이프라인

```mermaid
flowchart LR
    A[웹캠 영상] --> B[Haar Cascade<br/>얼굴 검출·크롭]
    B --> C[MICA<br/>단일 이미지 3D 복원]
    C --> D[identity.npy<br/>kpt68.npy<br/>mesh.ply]
    R[등록된 사람의<br/>MICA 결과] --> E
    D --> E[특징 5개 계산]
    E --> F[StandardScaler +<br/>Random Forest]
    F --> G[동일 인물 확률]
```

| 특징 | 계산 방법 |
| --- | --- |
| `cos_sim`, `identity_dist` | MICA identity 코드(300차원)의 코사인 유사도와 유클리드 거리 |
| `landmark_dist` | 68개 3D 랜드마크를 코끝 중심, 양 눈 바깥 거리로 정규화한 뒤 평균 거리 |
| `icp_fitness`, `icp_rmse` | 두 메시를 점군으로 다운샘플링(2 mm)하고 point-to-point ICP로 정합한 결과 |

## 결과

FaceScrub 공개 인물 사진으로 동일 인물 510쌍, 다른 인물 510쌍(총 1,020쌍)의 특징을 만들어 학습했습니다.

| 평가 | 정확도 | ROC-AUC |
| --- | ---: | ---: |
| 5-fold 교차검증 | 89.1% ± 2.0 | 0.957 ± 0.016 |
| 20% 홀드아웃 | 92.2% | 0.981 |

![혼동 행렬과 특징 중요도](docs/figures/classifier_results.png)

특징 하나만 썼을 때의 ROC-AUC는 `cos_sim` 0.959, `identity_dist` 0.951, `icp_rmse` 0.918, `landmark_dist` 0.913, `icp_fitness` 0.871이었습니다. 즉 **판별력의 대부분은 identity 임베딩에서 나오고**, 3D 기하 특징은 이번 데이터에서 성능을 크게 더하지 못했습니다. 3D 형태 정보가 실제로 도움이 되는 조건(조명·각도 변화가 큰 사진)을 따로 만들어 검증하는 것이 다음 과제입니다.

원래 데모 실행 화면(웹캠 캡처, MICA 복원, 판별):

<img src="docs/figures/run_capture_mica.png" width="49%"> <img src="docs/figures/run_verify.png" width="49%">

## 다시 정리하면서 고친 것 (2026년 12월)

발표 이후 코드를 다시 보며 학습과 추론이 서로 다른 특징을 쓰던 문제 두 가지를 찾아 고쳤습니다.

1. **정규화 불일치**: 분류기는 원래 값으로 학습했는데 추론 때만 `StandardScaler`를 적용하고 있었습니다. 저장된 모델을 정규화한 입력으로 평가하면 정확도가 46.6%로 우연 수준이었고, 원래 값으로 넣으면 84.8%였습니다. 이제 정규화와 분류기를 하나의 `Pipeline`으로 저장합니다.
2. **랜드마크 거리 단위 불일치**: 데이터셋은 정규화한 랜드마크 거리(약 0.02~0.05)를, 추론은 정규화하지 않은 거리(약 6~10)를 썼습니다. 학습과 추론이 같은 `src/features.py`를 쓰도록 합쳤습니다.

## 실행

```bash
pip install -r requirements.txt

# 1) 분류기 다시 학습 (data/face_comparison_dataset.csv 사용, 결과 그림도 갱신)
python src/train.py

# 2) MICA 결과 두 개 비교
python src/verify.py path/to/mica_output_A path/to/mica_output_B

# 3) 웹캠 -> MICA -> 판별 전체 실행
python pipeline.py --mica-dir ../MICA --reference path/to/enrolled_person
```

MICA는 이 저장소에 포함되어 있지 않습니다. [MICA 공식 저장소](https://github.com/Zielon/MICA)를 내려받고, 안내에 따라 FLAME 2020 모델과 사전학습 가중치(`data/pretrained/mica.tar`)를 받아 주세요. 두 파일은 재배포가 허용되지 않는 라이선스라 링크로 대신합니다.

학습 데이터를 처음부터 만들려면 [FaceScrub](http://vintage.winklerbros.net/facescrub.html)을 공식 스크립트로 받은 뒤 아래 순서로 실행합니다. 사진 원본은 저작권 때문에 저장소에 넣지 않았습니다.

```bash
python src/sample_facescrub.py --src facescrub/actors facescrub/actresses --dst facescrub/merged
# MICA demo.py로 facescrub/merged의 사진을 output/ 아래에 복원한 뒤
python src/build_dataset.py --mica-output output --csv data/face_comparison_dataset.csv
```

## 구성

```
pipeline.py               웹캠 -> MICA -> 판별 전체 실행
src/features.py           두 MICA 결과의 특징 5개 (학습·추론 공용)
src/train.py              분류기 학습, 교차검증, 결과 그림
src/verify.py             두 얼굴 판별
src/capture_face.py       Haar Cascade 얼굴 검출·저장
src/build_dataset.py      MICA 결과 폴더에서 동일/다른 인물 쌍 데이터 생성
src/sample_facescrub.py   FaceScrub에서 인물당 2장 추출
data/                     특징 데이터 1,020쌍 (사진 없음)
models/                   학습된 Pipeline (scikit-learn 1.9)
experiments/              학기 중 단계별 실험 코드 (원본 유지)
docs/                     결과 그림, AlbedoGAN 논문 요약
```

## 한계

- 같은 인물의 다른 사진 쌍이 학습과 평가에 함께 들어갈 수 있어, 인물 단위로 나눈 평가보다 점수가 높게 나왔을 수 있습니다.
- 사진 속 인물이 대부분 서양 배우라 다른 인구 집단에서의 성능은 확인하지 않았습니다.
- 생체 정보를 다루는 시스템이므로 실제 서비스에는 동의 절차와 오인식 대책이 필요합니다.
