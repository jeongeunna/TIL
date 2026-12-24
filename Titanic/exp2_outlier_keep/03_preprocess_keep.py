# 결측치(빈칸)만 수리하고, 실제 VIP 정보인 운임(Fare) 이상치는 그대로 유지하여 저장하기

from pathlib import Path
import pandas as pd

# 상위 폴더(.parent = Titanic)의 공용 원본 데이터를 읽어 중복 파일 생성을 방지
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "titanic" / "train.csv"
SAVE_PATH = BASE_DIR / "titanic_keep_outlier.csv"

try:
    train_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")
    raise

# 1. 결측치(NaN)는 모델 학습 시 에러를 유발하므로 실험 1과 동일하게 보완
train_df["Age"] = train_df["Age"].fillna(
    train_df.groupby(["Pclass", "Sex"])["Age"].transform("median")
)
train_df["Embarked"] = train_df["Embarked"].fillna(train_df["Embarked"].mode()[0])
train_df = train_df.drop(columns=["Cabin"])

# 2. 이상치(IQR 상한선 초과)가 오류가 아닌 핵심 생존 신호인지 실제 생존율로 검증
q1 = train_df["Fare"].quantile(0.25)
q3 = train_df["Fare"].quantile(0.75)
upper_bound = q3 + 1.5 * (q3 - q1)

normal_fare_df = train_df[train_df["Fare"] <= upper_bound]
high_fare_df = train_df[train_df["Fare"] > upper_bound]

print(f"=== 이상치 기준 상한선: {upper_bound:.2f} 달러 ===")
print(f"- 일반 운임({len(normal_fare_df)}명) 생존율: {normal_fare_df['Survived'].mean() * 100:.2f}%")
print(f"- 고액 운임 이상치({len(high_fare_df)}명) 생존율: {high_fare_df['Survived'].mean() * 100:.2f}%")
print(f"- 깎지 않고 유지한 Fare 최댓값: {train_df['Fare'].max():.2f} 달러")

# 3. 고액 운임 격차 정보를 온전히 보존하기 위해 clip 없이 그대로 저장
train_df.to_csv(SAVE_PATH, index=False)
print(f"\n저장 완료: {SAVE_PATH}")
