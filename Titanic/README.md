# Kaggle Titanic 생존/사망 데이터 분석 및 이상치 처리 비교 실습

데이터 출처: [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

## 실습 목표
1. 성별(`Sex`), 나이(`Age`), 객실 등급(`Pclass`, First Class 여부)과 사망·생존의 연관성을 `Pandas`로 정량 분석
2. 운임(`Fare`) 이상치(`Outlier`)를 **상한선으로 깎았을 때(`exp1`)**와 **그대로 유지했을 때(`exp2`)**의 모델별 예측 성능 비교 검증

---

## 디렉터리 구조
```text
Titanic/
├── titanic/                              # 공용 원본 데이터 (train.csv, test.csv, gender_submission.csv)
├── 01_data_check.py                      # [공통 1단계] 데이터 구조, 결측치(isnull), 기초 통계량(describe) 탐색
├── 02_survival_analysis.py               # [공통 2단계] 성별·객실 등급·연령대별 생존율 및 사망률 분석
├── exp1_outlier_clip/                    # [실험 1] IQR 상한선(65.63)으로 Fare 이상치를 Clipping한 버전
│   ├── 03_preprocess_outlier.py
│   ├── 04_predict_model.py
│   └── titanic_cleaned.csv
└── exp2_outlier_keep/                    # [실험 2] Fare 이상치(512.33)를 깎지 않고 그대로 유지한 버전
    ├── 03_preprocess_keep.py
    ├── 04_predict_keep.py
    └── titanic_keep_outlier.csv
```

---

## 주요 분석 및 실험 비교 결과

### 1. 사망률 핵심 통계 (`02_survival_analysis.py`)
- **성별 사망률**: 남성 **`81.1%`** vs 여성 **`25.8%`**
- **객실 등급별 사망률**: First Class(`1등석`) **`37.0%`** / `2등석` **`52.7%`** / `3등석` **`75.8%`** (1등석 여성 사망률 **`3.2%`** vs 3등석 남성 사망률 **`86.5%`**)
- **연령대별 사망률**: 어린이(`0~12세`) **`42.0%`** → 노년층(`60세+`) **`73.1%`**

### 2. 이상치(`Fare > 65.63`) 승객의 실제 생존 특성 (`03_preprocess_keep.py`)
| 구분 | 인원수 | 실제 생존율 | 해석 |
| :--- | :---: | :---: | :--- |
| 일반 운임 (`65.63` 이하) | 775명 | `33.94%` | 약 3명 중 1명 생존 |
| **고액 운임 이상치 (`65.63` 초과)** | 116명 | **`68.10%`** | 일반 승객 대비 **생존율 2배 이상** (오류가 아닌 실제 1등석 VIP 신호) |
| **최고액 운임 (`512.33` 달러)** | 3명 | **`100.00%`** | 전원 생존 |

### 3. 이상치 처리 방식별 모델 예측 정확도 비교 (`04_predict_keep.py`)
| 실험 구분 | `Fare` 최댓값 | `RandomForest` | `LogisticRegression` |
| :--- | :---: | :---: | :---: |
| **실험 1 (`exp1_outlier_clip`)** | `65.63` | `81.01%` | `81.56%` |
| **실험 2 (`exp2_outlier_keep`)** | `512.33` | **`81.01%`** | **`82.12%` (+0.56%p)** |

- **결론**: `RandomForest` 같은 트리 모델은 기준값 분할 방식이라 이상치 유무에 영향받지 않으며(`81.01%`), `LogisticRegression`은 실제 VIP 고액 운임 격차가 보존될 때 오히려 정확도가 `82.12%`로 상승함.
