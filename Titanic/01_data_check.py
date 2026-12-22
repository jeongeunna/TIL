# train.csv을 열어서 빈칸이면 True, 값이 있으면 False로 검사한 뒤 합계(sum)를 내서 "어디에 빈칸이 몇 개 있는지, 숫자가 이상하게 큰 건 없는지" 확인만 한 단계

from pathlib import Path
import pandas as pd

# csv를 찾을 수 있도록 파일 경로 찾기
DATA_PATH = Path(__file__).resolve().parent / "titanic" / "train.csv"

try:
    train_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"데이터 파일을 찾을 수 없습니다. 경로를 확인하세요: {DATA_PATH}")
    raise

print("=== 상위 5개 행 ===")
print(train_df.head()) #df: dataframe / head: 표의 맨 앞 부분만 미리 보기

print("\n=== 컬럼별 결측치 개수 ===")
print(train_df.isnull().sum()) # 표의 모든 칸을 검사해서 비어있으면 (nan) true, 값이 있으면 false로 표를 만듦

print("\n=== 수치형 변수 기초 통계량 ===")
print(train_df.describe()) # 숫자 컬럼들의 기초 통계 요약표