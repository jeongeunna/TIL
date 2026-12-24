# 고장 난 데이터 수리해서 새 파일로 저장하기 (전처리)

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "titanic" / "train.csv"
SAVE_PATH = BASE_DIR / "titanic_cleaned.csv"

try:
    train_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")
    raise

# 결측치(NaN) 처리
# Age(177개): 등급과 성별에 따라 나이 분포가 다르므로 (Pclass, Sex) 그룹별 중앙값으로 채움
train_df["Age"] = train_df["Age"].fillna(
    train_df.groupby(["Pclass", "Sex"])["Age"].transform("median")
)

# Embarked(2개): 가장 많이 탑승한 항구(최빈값, mode)로 채움
train_df["Embarked"] = train_df["Embarked"].fillna(train_df["Embarked"].mode()[0])

# Cabin(687개): 77%가 비어 있어 왜곡 위험이 크므로 컬럼 제거
train_df = train_df.drop(columns=["Cabin"])

# 이상치(Outlier) 탐지 및 처리 - IQR(사분위수 범위) 방식
q1 = train_df["Fare"].quantile(0.25)
q3 = train_df["Fare"].quantile(0.75)
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr

outlier_count = (train_df["Fare"] > upper_bound).sum()
print(f"Fare 이상치 상한선: {upper_bound:.2f} / 탐지된 이상치: {outlier_count}개")
print(f"처리 전 Fare 최댓값: {train_df['Fare'].max():.2f}")

# 1등석 승객 행을 삭제하지 않고 극단값만 상한선으로 눌러 데이터 손실 방지
train_df["Fare"] = train_df["Fare"].clip(upper=upper_bound)
print(f"처리 후 Fare 최댓값: {train_df['Fare'].max():.2f}")

# 빈칸이 모두 사라졌는지 확인 후 다음 단계(예측 모델)용 CSV 저장
print("\n=== 전처리 후 남은 결측치 개수 ===")
print(train_df.isnull().sum())

train_df.to_csv(SAVE_PATH, index=False)
print(f"\n저장 완료: {SAVE_PATH}")