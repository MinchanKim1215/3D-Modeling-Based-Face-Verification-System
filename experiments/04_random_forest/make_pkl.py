import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. 데이터 불러오기
df = pd.read_csv("../../data/face_comparison_dataset.csv")

# 2. 피쳐와 타깃 나누기
X = df.drop(columns=["label"])
y = df["label"]

# 3. 학습/검증 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 모델 학습
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. 모델 저장
joblib.dump(model, "face_classifier.pkl")