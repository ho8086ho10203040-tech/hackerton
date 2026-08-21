import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


# ============================================================
# 0. 기본 설정
# ============================================================

INPUT_FILE = "ThermoStack_expanded_1000.csv"
RESULT_DIR = "results"

TARGET = "Future_Package_Max_Temp_10min_C"

os.makedirs(RESULT_DIR, exist_ok=True)


print("=" * 75)
print("ThermoStack - 05 Future Package Temperature AI")
print("=" * 75)


# ============================================================
# 1. 확장 데이터 불러오기
# ============================================================

df = pd.read_csv(INPUT_FILE)


print(
    f"\n데이터 크기: "
    f"{df.shape[0]} rows x "
    f"{df.shape[1]} columns"
)


# ============================================================
# 2. AI Feature 선정
#
# 중요:
# Future_HBM_Temp_10min_C
# Future_GPU_Temp_10min_C
# Future_CPO_Temp_10min_C
# Thermal_Risk_Index
#
# 등은 Target 계산 이후의 값이므로 입력에서 제외
#
# → Data Leakage 방지
# ============================================================

features = [

    # 패키지 / 공정
    "HBM_Stack_Hi",
    "TSV_Resistance_Ohm",
    "Warpage_um",

    # 전력
    "GPU_Power_W",
    "Laser_Power_W",

    # 주변 환경
    "Ambient_Temp_C",

    # 현재 온도
    "HBM_Temp_C",
    "GPU_Temp_C",
    "CPO_Temp_C",

    # 현재 부하
    "GPU_Utilization_pct",
    "HBM_Load_pct",
    "CPO_Traffic_pct",

    # 현재 냉각 조건
    "Fan_RPM",
    "Coolant_Inlet_Temp_C",
    "Coolant_Flow_LPM"

]


# ============================================================
# 3. 필수 컬럼 확인
# ============================================================

required_columns = features + [TARGET]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]


if missing_columns:

    raise ValueError(
        f"다음 컬럼이 없습니다: {missing_columns}"
    )


print("\nTarget:")
print(" →", TARGET)

print("\n사용 Feature:")

for i, feature in enumerate(
    features,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# ============================================================
# 4. 모델링용 데이터 생성
# ============================================================

model_df = df[
    features + [TARGET]
].dropna()


X = model_df[
    features
]

y = model_df[
    TARGET
]


print(
    "\n모델링 데이터:",
    X.shape
)


# ============================================================
# 5. Train / Test 분리
#
# Train : 80%
# Test  : 20%
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42

)


print(
    "Train:",
    X_train.shape
)

print(
    "Test :",
    X_test.shape
)


# ============================================================
# 6. 비교할 모델
# ============================================================

models = {

    "Linear Regression":

        LinearRegression(),

    "Random Forest":

        RandomForestRegressor(

            n_estimators=400,

            max_depth=None,

            min_samples_leaf=2,

            random_state=42,

            n_jobs=-1

        ),

    "Gradient Boosting":

        GradientBoostingRegressor(

            n_estimators=250,

            learning_rate=0.05,

            max_depth=3,

            random_state=42

        )

}


# ============================================================
# 7. AI 학습
# ============================================================

results = []

trained_models = {}

predictions = {}


print(
    "\n"
    + "=" * 75
)

print(
    "10분 후 Package 최고온도 예측 모델 학습"
)

print(
    "=" * 75
)


for model_name, model in models.items():

    print(
        f"\n{model_name} 학습 중..."
    )


    # -------------------------
    # 학습
    # -------------------------

    model.fit(
        X_train,
        y_train
    )


    # -------------------------
    # 예측
    # -------------------------

    pred = model.predict(
        X_test
    )


    # -------------------------
    # 평가
    # -------------------------

    mae = mean_absolute_error(
        y_test,
        pred
    )


    rmse = np.sqrt(

        mean_squared_error(
            y_test,
            pred
        )

    )


    r2 = r2_score(
        y_test,
        pred
    )


    results.append({

        "Model":
            model_name,

        "MAE_C":
            mae,

        "RMSE_C":
            rmse,

        "R2":
            r2

    })


    trained_models[
        model_name
    ] = model


    predictions[
        model_name
    ] = pred


    print(
        f"MAE  = {mae:.4f} C"
    )

    print(
        f"RMSE = {rmse:.4f} C"
    )

    print(
        f"R2   = {r2:.4f}"
    )


# ============================================================
# 8. 모델 비교
# ============================================================

results_df = pd.DataFrame(
    results
)


# 온도예측에서는 RMSE가 낮은 모델을
# 최종 모델로 선정
results_df = results_df.sort_values(

    "RMSE_C",

    ascending=True

).reset_index(
    drop=True
)


print(
    "\n"
    + "=" * 75
)

print(
    "모델 성능 비교"
)

print(
    "=" * 75
)


print(

    results_df.to_string(

        index=False,

        formatters={

            "MAE_C":
                "{:.4f}".format,

            "RMSE_C":
                "{:.4f}".format,

            "R2":
                "{:.4f}".format

        }

    )

)


# ============================================================
# 9. Best Model 선택
# ============================================================

best_model_name = results_df.loc[
    0,
    "Model"
]


best_model = trained_models[
    best_model_name
]


best_prediction = predictions[
    best_model_name
]


print(
    "\n최종 선정 모델:"
)

print(
    " →",
    best_model_name
)


# ============================================================
# 10. 모델 성능 CSV 저장
# ============================================================

results_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "16_Temperature_Model_Performance.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 11. MAE / RMSE 비교 그래프
# ============================================================

x = np.arange(
    len(results_df)
)

width = 0.35


plt.figure(
    figsize=(9, 6)
)


plt.bar(

    x - width / 2,

    results_df[
        "MAE_C"
    ],

    width,

    label="MAE"

)


plt.bar(

    x + width / 2,

    results_df[
        "RMSE_C"
    ],

    width,

    label="RMSE"

)


plt.xticks(

    x,

    results_df[
        "Model"
    ],

    rotation=10

)


plt.ylabel(
    "Temperature Error (C)"
)


plt.title(
    "Future Temperature Prediction Error"
)


plt.legend()


plt.grid(
    axis="y",
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "16_Temperature_Model_Error.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 12. R2 비교 그래프
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.bar(

    results_df[
        "Model"
    ],

    results_df[
        "R2"
    ]

)


plt.ylabel(
    "R2 Score"
)


plt.title(
    "Future Temperature Prediction R2"
)


plt.ylim(
    0,
    1
)


plt.grid(
    axis="y",
    alpha=0.3
)


for i, value in enumerate(

    results_df[
        "R2"
    ]

):

    plt.text(

        i,

        value + 0.015,

        f"{value:.3f}",

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "17_Temperature_Model_R2.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 13. Actual vs Predicted
# ============================================================

plt.figure(
    figsize=(8, 7)
)


plt.scatter(

    y_test,

    best_prediction,

    alpha=0.55

)


minimum = min(

    y_test.min(),

    best_prediction.min()

)


maximum = max(

    y_test.max(),

    best_prediction.max()

)


plt.plot(

    [
        minimum,
        maximum
    ],

    [
        minimum,
        maximum
    ],

    linestyle="--"

)


plt.xlabel(
    "Actual Future Package Max Temp (C)"
)


plt.ylabel(
    "Predicted Future Package Max Temp (C)"
)


plt.title(

    f"Actual vs Predicted Future Temperature\n"
    f"{best_model_name}"

)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "18_Temperature_Actual_vs_Predicted.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 14. 예측 오차 계산
# ============================================================

error = (

    y_test.values

    - best_prediction

)


absolute_error = np.abs(
    error
)


print(
    "\n"
    + "=" * 75
)

print(
    "Best Model 오차 분석"
)

print(
    "=" * 75
)


print(
    f"평균 절대오차 : "
    f"{absolute_error.mean():.4f} C"
)


print(
    f"중앙 절대오차 : "
    f"{np.median(absolute_error):.4f} C"
)


print(
    f"최대 절대오차 : "
    f"{absolute_error.max():.4f} C"
)


# ============================================================
# 15. Residual 그래프
# ============================================================

plt.figure(
    figsize=(8, 6)
)


plt.scatter(

    best_prediction,

    error,

    alpha=0.55

)


plt.axhline(
    0,
    linestyle="--"
)


plt.xlabel(
    "Predicted Temperature (C)"
)


plt.ylabel(
    "Residual: Actual - Predicted (C)"
)


plt.title(
    "Temperature Prediction Residuals"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "19_Temperature_Residuals.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 16. Permutation Feature Importance
#
# 어떤 모델이 선택되더라도
# 동일 기준으로 변수 중요도 평가
# ============================================================

print(
    "\nFeature Importance 계산 중..."
)


permutation = permutation_importance(

    best_model,

    X_test,

    y_test,

    n_repeats=15,

    random_state=42,

    scoring="neg_mean_absolute_error",

    n_jobs=-1

)


importance_df = pd.DataFrame({

    "Feature":
        features,

    "Importance":
        permutation.importances_mean

})


importance_df = importance_df.sort_values(

    "Importance",

    ascending=False

).reset_index(
    drop=True
)


print(
    "\n"
    + "=" * 75
)

print(
    "Feature Importance"
)

print(
    "=" * 75
)


print(

    importance_df.to_string(

        index=False,

        formatters={

            "Importance":
                "{:.5f}".format

        }

    )

)


importance_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "20_Temperature_Feature_Importance.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 17. Feature Importance 그래프
# ============================================================

top10 = importance_df.head(
    10
)


plt.figure(
    figsize=(10, 7)
)


plt.barh(

    top10[
        "Feature"
    ][::-1],

    top10[
        "Importance"
    ][::-1]

)


plt.xlabel(
    "Permutation Importance"
)


plt.title(

    f"TOP 10 Temperature Prediction Features\n"
    f"{best_model_name}"

)


plt.grid(
    axis="x",
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "20_Temperature_Feature_Importance.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 18. Test 결과 상세 저장
# ============================================================

test_index = X_test.index


test_result = df.loc[

    test_index,

    [

        "Lot_ID",

        "Wafer_ID",

        "HBM_Stack_Hi",

        "HBM_Temp_C",

        "GPU_Temp_C",

        "CPO_Temp_C",

        "Fan_RPM",

        "Coolant_Inlet_Temp_C",

        "Coolant_Flow_LPM",

        TARGET

    ]

].copy()


test_result[
    "AI_Predicted_Temp_C"
] = best_prediction


test_result[
    "Absolute_Error_C"
] = np.abs(

    test_result[
        TARGET
    ]

    -

    test_result[
        "AI_Predicted_Temp_C"
    ]

)


test_result.to_csv(

    os.path.join(

        RESULT_DIR,

        "21_Temperature_Test_Predictions.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 19. 전체 1000건 예측
# ============================================================

all_prediction = best_model.predict(

    df[
        features
    ]

)


df_prediction = df.copy()


df_prediction[
    "AI_Predicted_Future_Max_Temp_C"
] = all_prediction


# ============================================================
# 20. 예측 고온 Lot TOP 10
# ============================================================

high_temp_lots = (

    df_prediction

    .sort_values(

        "AI_Predicted_Future_Max_Temp_C",

        ascending=False

    )

    .head(10)

)


display_columns = [

    "Lot_ID",

    "Wafer_ID",

    "HBM_Stack_Hi",

    "HBM_Temp_C",

    "GPU_Temp_C",

    "CPO_Temp_C",

    "GPU_Power_W",

    "GPU_Utilization_pct",

    "HBM_Load_pct",

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM",

    TARGET,

    "AI_Predicted_Future_Max_Temp_C",

    "Hotspot_Zone",

    "Thermal_Risk_Level"

]


print(
    "\n"
    + "=" * 75
)

print(
    "AI 예측 고온 Lot TOP 10"
)

print(
    "=" * 75
)


print(

    high_temp_lots[

        display_columns

    ].to_string(

        index=False

    )

)


high_temp_lots[

    display_columns

].to_csv(

    os.path.join(

        RESULT_DIR,

        "22_High_Temperature_Lot_TOP10.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 21. 전체 AI 결과 저장
# ============================================================

df_prediction.to_csv(

    os.path.join(

        RESULT_DIR,

        "23_All_Temperature_AI_Predictions.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 22. Best Model 저장
#
# 06 What-if Simulation에서 그대로 사용
# ============================================================

model_package = {

    "model":
        best_model,

    "features":
        features,

    "target":
        TARGET,

    "best_model_name":
        best_model_name

}


joblib.dump(

    model_package,

    "ThermoStack_Temperature_Model.joblib"

)


# ============================================================
# 23. 완료
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "05 Temperature AI 완료"
)

print(
    "=" * 75
)


print(
    f"\nBest Model = {best_model_name}"
)


best_row = results_df.iloc[
    0
]


print(
    f"MAE  = "
    f"{best_row['MAE_C']:.4f} C"
)


print(
    f"RMSE = "
    f"{best_row['RMSE_C']:.4f} C"
)


print(
    f"R2   = "
    f"{best_row['R2']:.4f}"
)


print(
    "\n저장된 AI 모델:"
)

print(
    "ThermoStack_Temperature_Model.joblib"
)


print(
    "\nresults 폴더:"
)

print(
    "16_Temperature_Model_Performance.csv"
)

print(
    "16_Temperature_Model_Error.png"
)

print(
    "17_Temperature_Model_R2.png"
)

print(
    "18_Temperature_Actual_vs_Predicted.png"
)

print(
    "19_Temperature_Residuals.png"
)

print(
    "20_Temperature_Feature_Importance.csv"
)

print(
    "20_Temperature_Feature_Importance.png"
)

print(
    "21_Temperature_Test_Predictions.csv"
)

print(
    "22_High_Temperature_Lot_TOP10.csv"
)

print(
    "23_All_Temperature_AI_Predictions.csv"
)


print(
    "\n주의:"
)

print(

    "본 성능은 교육용 합성 Thermal PoC "
    "데이터에 대한 결과입니다."

)

print(

    "실제 FAB 데이터 성능으로 표현하면 안 됩니다."

)