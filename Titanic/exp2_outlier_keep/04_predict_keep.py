# 이상치를 유지한 데이터(exp2)와 상한선으로 깎은 데이터(exp1)의 모델별 예측 정확도 비교

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
KEEP_PATH = BASE_DIR / "titanic_keep_outlier.csv"
CLIP_PATH = BASE_DIR.parent / "exp1_outlier_clip" / "titanic_cleaned.csv"


def evaluate_dataset(csv_path: Path, label: str) -> None:
    """동일한 분할 조건(random_state=42)에서 이상치 처리 방식만 달리하여 모델 정확도를 비교한다."""
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"전처리 파일을 찾을 수 없습니다. 03번 파일을 먼저 실행하세요: {csv_path}")
        raise

    # 문자열 범주형 변수를 모델 연산이 가능한 수치로 인코딩
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]
    X = df[features]
    y = df["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1) 구간 분할 기반 나무 모델 (이상치에 덜 민감함)
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_acc = accuracy_score(y_val, rf_model.predict(X_val)) * 100

    # 2) 수치 크기·기울기 기반 선형 모델 (운임 격차를 연속 확률로 반영함)
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_acc = accuracy_score(y_val, lr_model.predict(X_val)) * 100

    print(f"[{label}] (Fare max={df['Fare'].max():.2f})")
    print(f"  - RandomForest 정확도      : {rf_acc:.2f}%")
    print(f"  - LogisticRegression 정확도: {lr_acc:.2f}%\n")


if __name__ == "__main__":
    print("=== 실험 1(이상치 Clipping) vs 실험 2(이상치 유지) 성능 비교 ===\n")
    evaluate_dataset(CLIP_PATH, "실험 1: 이상치 Clipping (65.63)")
    evaluate_dataset(KEEP_PATH, "실험 2: 이상치 그대로 유지 (512.33)")
