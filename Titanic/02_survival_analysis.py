# train.csv을 가지고 성별, 객실 등급, 나이대별로 묶어서 생존율과 사망률을 소수점 셋째 자리까지 표로 뽑아본 단계

from pathlib import Path
import pandas as pd

# csv를 찾을 수 있도록 파일 경로 찾기
DATA_PATH = Path(__file__).resolve().parent / "titanic" / "train.csv"

# 경로를 통해 파일을 못 찾으면 나오는 예기치 못한 상황일  때
try:
    train_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")
    raise

# 사망=1, 생존=0
train_df["Dead"] = 1 - train_df["Survived"]

# 성별에 따른 생존율 / 사망률
print("=== 성별 생존율 및 사망률 ===")
print(train_df.groupby("Sex")[["Survived", "Dead"]].mean().round(3)) # round 소수점 셋째 자리까지 반올림

# 객실 등급(1=First Class, 2=Second, 3=Third)별 생존율 / 사망률
print("\n=== 객실 등급(Pclass)별 생존율 및 사망률 ===")
print(train_df.groupby("Pclass")[["Survived", "Dead"]].mean().round(3))

# 객실 등급 x 성별 교차 사망률 (1등석 여성 / 3등석 남성 비교)
print("\n=== 객실 등급 x 성별 사망률 교차표 ===")
print(
    pd.pivot_table(
        train_df, values="Dead", index="Pclass", columns="Sex", aggfunc="mean"
    ).round(3)
)

# Age는 구간으로 묶어야 연령대별 사망 패턴이 보임
train_df["AgeGroup"] = pd.cut(
    train_df["Age"],
    bins=[0, 12, 19, 39, 59, 100],
    labels=["Child(0-12)", "Teen(13-19)", "Adult(20-39)", "Middle(40-59)", "Senior(60+)"],
)

print("\n=== 연령대(AgeGroup)별 생존율 및 사망률 ===")
print(train_df.groupby("AgeGroup", observed=False)[["Survived", "Dead"]].mean().round(3))