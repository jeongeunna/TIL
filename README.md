# TIL / Study

## 디렉터리 구조 (Directory Structure)
```text
.
├── AICE/
│   ├── Part_1/          # Python 기초 자료구조, NumPy 배열 및 필수 라이브러리 환경 실습
│   └── Part_2/          # AICE 후속 파트 실습 (진행 예정)
├── Titanic/             # Kaggle 타이타닉 생존/사망 연관성 분석, 이상치 처리 및 예측 모델링
└── Python/              # Python 기본 문법 및 코딩 기초 연습 (진행 예정)
```

---

## 학습 기록 (Study Log)

### Data Analysis & ML Practice
- [x] **Kaggle Titanic: 생존/사망 요인 분석 및 이상치 처리 비교 실험 ([`Titanic/`](./Titanic))**
  - [`01_data_check.py`](./Titanic/01_data_check.py): `Pandas` `DataFrame` 로드, 결측치(`isnull`) 및 기초 통계량(`describe`) 탐색
  - [`02_survival_analysis.py`](./Titanic/02_survival_analysis.py): 성별(`Sex`), 객실 등급(`Pclass`), 연령대(`AgeGroup`)별 사망률·생존율 분석 (`groupby`, `pivot_table`, `cut`)
  - [`exp1_outlier_clip/`](./Titanic/exp1_outlier_clip): 결측치 대체 및 `IQR` 상한선(`65.63`) 기준 운임 이상치 `Clipping` 전처리 · 예측 (`81.01%`)
  - [`exp2_outlier_keep/`](./Titanic/exp2_outlier_keep): 고액 운임 이상치(`512.33`) 유지 전처리 및 처리 방식별 모델(`RandomForest` `81.01%` / `LogisticRegression` `82.12%`) 비교 실험

### AICE
- [x] **Part 1: 기초 문법 및 분석 환경 점검**
  - [`Variable.py`](./AICE/Part_1/Variable.py): 변수 선언 및 기본 출력 연습
  - [`List.py`](./AICE/Part_1/List.py): 1차원 리스트(`list`) 생성 및 출력
  - [`2D-List.py`](./AICE/Part_1/2D-List.py): 2차원 리스트 인덱싱 실습
  - [`Dictionary.py`](./AICE/Part_1/Dictionary.py): 딕셔너리(`dict`) Key-Value 구조 연습
  - [`Numpy.py`](./AICE/Part_1/Numpy.py): Python 리스트를 `NumPy` 배열(`ndarray`)로 변환 및 타입 확인
  - [`라이브러리_환경.py`](./AICE/Part_1/라이브러리_환경.py): 데이터 분석·시각화·머신러닝 필수 패키지 로드 테스트
- [ ] **Part 2: 데이터 분석 및 모델링 실습**

### Python
- [ ] 기초 문법(조건문, 반복문, 함수 등) 직접 구현 연습

---

## 실습 환경 및 라이브러리 (Environment)
- **Language**: `Python`
- **Data & Array**: `NumPy`, `Pandas`
- **Visualization**: `Matplotlib`, `Seaborn`
- **ML / DL**: `Scikit-learn`, `XGBoost`, `TensorFlow`
