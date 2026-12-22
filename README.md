# TIL / Study (Python & AICE)

## 시작하게 된 이유 (Motivation)
AI 시대에 코드가 자동으로 생성되는 환경일수록, 직접 코드를 읽고 바닥부터 작성할 줄 아는 기본기가 중요하다고 생각했습니다.  
도구에 의존하기보다 **처음부터 원초적으로 직접 타이핑하며 코딩 감각을 되찾는 과정**과 **AICE(AI Certificate for Everyone) 자격증 준비 과정**을 꾸준히 기록하는 연습용(TIL / Study) 저장소입니다.

---

## 학습 목표 (Goals)
- **Back to Basics**: Python 기초 문법과 자료구조를 처음부터 직접 작성하며 체화하기
- **AICE 자격증 취득**: 데이터 처리, 시각화, 머신러닝/딥러닝 기초 실습 및 자격증 대비

---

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
- [x] **Kaggle Titanic: 생존/사망 요인 분석 및 예측 ([`Titanic/`](./Titanic))**
  - [`01_data_check.py`](./Titanic/01_data_check.py): `Pandas` `DataFrame` 로드, 결측치(`isnull`) 및 기초 통계량(`describe`) 탐색
  - [`02_survival_analysis.py`](./Titanic/02_survival_analysis.py): 성별(`Sex`), 객실 등급(`Pclass`), 연령대(`AgeGroup`)별 사망률·생존율 분석 (`groupby`, `pivot_table`, `cut`)
  - [`03_preprocess_outlier.py`](./Titanic/03_preprocess_outlier.py): 결측치 대체(`median`, `mode`) 및 `IQR` 기준 운임(`Fare`) 이상치 `Clipping` 전처리
  - [`04_predict_model.py`](./Titanic/04_predict_model.py): 범주형 인코딩(`map`, `get_dummies`) 및 `RandomForestClassifier` 생존 예측 (검증 정확도 **81.01%**)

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
