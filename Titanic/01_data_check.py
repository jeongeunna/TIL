from pathlib import Path
import pandas as pd

# csv를 찾을 수 있도록 파일 경로 찾기
DATA_PATH = Path(__file__).resolve().parent / "titanic" / "train.csv"

try:
    train_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"데이터 파일을 찾을 수 없습니다. 경로를 확인하세요: {DATA_PATH}")
    raise

# 데이터가 어떻게 새 ㅇ겼
print("=== 상위 5개 행 ===")
print(train_df.head()) #df: dataframe / head: 표의 맨 앞 부분만 미리 보기

print("\n=== 컬럼별 결측치 개수 ===")
print(train_df.isnull().sum()) # 표의 모든 칸을 검사해서 비어있으면 (nan) true, 값이 있으면 false로 표를 만듦

print("\n=== 수치형 변수 기초 통계량 ===")
print(train_df.describe()) # 숫자 컬ㄹ머들의 기초 통계 요약표