# 글자를 숫자로 번역한 뒤, AI에게 공부시키고 시험 보기

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "titanic_cleaned.csv"

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"전처리된 파일이 없습니다. 03번 파일을 먼저 실행하세요: {DATA_PATH}")
    raise

# 문자열 데이터를 모델이 계산할 수 있도록 숫자로 변환(Encoding)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1}) # 값이 딱 2종류뿐일 때 0과 1로 1:1 치환
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

# 예측에 사용할 원인 변수(X, 문제지)와 맞혀야 할 결과(y, 정답지) 분리
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]
X = df[features]
y = df["Survived"]

# 학습용(80%)과 성능 검증용(20%) 데이터 분리 (random_state 고정으로 실행할 때마다 동일한 분할 유지)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 랜덤 포레스트 모델 생성 및 학습(fit = 문제지와 정답지를 주고 규칙 학습)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 숨겨둔 검증용 문제지(X_val)로 생존/사망 예측 후 실제 정답(y_val)과 비교 채점
predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)
print(f"=== 생존/사망 예측 정확도: {accuracy * 100:.2f}% ===")

# 모델이 생사를 판단할 때 어떤 변수를 가장 중요하게 봤는지 순위 확인
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\n=== 생존/사망 결정 변수 중요도 (합계 = 1.0) ===")
print(importances.round(3))