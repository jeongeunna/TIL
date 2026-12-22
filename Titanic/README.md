# Kaggle Titanic 생존/사망 데이터 분석 및 예측 실습

데이터 출처: [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

## 실습 목표
1. 성별(`Sex`), 나이(`Age`), 객실 등급(`Pclass`, First Class 여부)이 승객의 사망·생존과 얼마나 관련되어 있는지 `Pandas`로 정량 분석
2. 결측치(`NaN`) 및 극단적인 운임(`Fare`) 이상치(`Outlier`)를 데이터 손실 없이 전처리
3. `RandomForestClassifier` 모델로 생존/사망을 예측하고 변수 중요도(`feature_importances_`) 검증

---

## 파일 구성 및 단계별 내용
- [`01_data_check.py`](./01_data_check.py): 데이터 구조(`head`), 컬럼별 결측치(`isnull().sum()`), 기초 통계량(`describe`) 확인
- [`02_survival_analysis.py`](./02_survival_analysis.py): 성별·객실 등급·연령대 구간(`pd.cut`)별 생존율/사망률 집계 및 교차표(`pivot_table`) 분석
- [`03_preprocess_outlier.py`](./03_preprocess_outlier.py):
  - 결측치 처리: `Age`는 `(Pclass, Sex)` 그룹별 중앙값(`median`), `Embarked`는 최빈값(`mode`)으로 대체, `Cabin`(77% 결측) 제거
  - 이상치 처리: `Fare`의 `IQR` 상한선(`65.63`) 초과 116건을 행 삭제 대신 상한값으로 제한(`clip`)하여 1등석 승객 데이터 보존
- [`04_predict_model.py`](./04_predict_model.py): `One-Hot Encoding`(`get_dummies`), 학습/검증 분할(`train_test_split`), 랜덤 포레스트 학습 및 정확도·변수 중요도 평가

---

## 주요 분석 및 모델링 결과
- **성별 사망률**: 남성 **`81.1%`** vs 여성 **`25.8%`**
- **객실 등급별 사망률**: First Class(`1등석`) **`37.0%`** / `2등석` **`52.7%`** / `3등석` **`75.8%`** (1등석 여성 사망률 **`3.2%`** vs 3등석 남성 사망률 **`86.5%`**)
- **연령대별 사망률**: 어린이(`0~12세`) **`42.0%`** → 노년층(`60세+`) **`73.1%`**
- **생존 예측 정확도**: **`81.01%`** (`Sex` 45.5% + `Fare` 17.2% + `Pclass` 12.9% + `Age` 12.4% = 상위 4개 변수가 결정력의 **88.0%** 차지)
