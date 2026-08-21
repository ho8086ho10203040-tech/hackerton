import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


# ============================================================
# 0. 기본 설정
# ============================================================

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_FILE = "ThermoStack_expanded_1000.csv"
RESULT_DIR = "results"

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

RANDOM_STATE = 42


print("=" * 75)
print("ThermoStack - Multi Horizon AI")
print("1 / 5 / 10 min Future Temperature Prediction")
print("=" * 75)


# ============================================================
# 1. 데이터 불러오기
# ============================================================

df = pd.read_csv(
    DATA_FILE
)

print("\n데이터 크기:")
print(df.shape)


# ============================================================
# 2. 현재 Package 최고온도 계산
# ============================================================

required_temp_cols = [
    "HBM_Temp_C",
    "GPU_Temp_C",
    "CPO_Temp_C"
]

for col in required_temp_cols:

    if col not in df.columns:

        raise ValueError(
            f"{col} 컬럼이 없습니다."
        )


df[
    "Current_Package_Max_Temp_C"
] = df[
    required_temp_cols
].max(
    axis=1
)


# ============================================================
# 3. 기존 10분 Target 확인
# ============================================================

TARGET_10 = (
    "Future_Package_Max_Temp_10min_C"
)

if TARGET_10 not in df.columns:

    raise ValueError(
        f"{TARGET_10} 컬럼이 없습니다."
    )


# ============================================================
# 4. 1분 / 5분 Future Temperature 생성
#
# 현재 → 10분 후 온도까지의 변화를
# 1차 열응답(first-order thermal response) 형태로 보간
#
# 주의:
# 실제 실측 1분/5분 데이터가 아니라
# 교육용 Synthetic PoC Target
# ============================================================

TAU_MIN = 6.0


def thermal_progress(
    minute,
    tau=TAU_MIN
):

    numerator = (
        1
        - np.exp(
            -minute / tau
        )
    )

    denominator = (
        1
        - np.exp(
            -10 / tau
        )
    )

    return (
        numerator
        / denominator
    )


alpha_1 = thermal_progress(
    1
)

alpha_5 = thermal_progress(
    5
)

alpha_10 = thermal_progress(
    10
)


print("\n[Thermal Response Weight]")

print(
    f"1 min  alpha = {alpha_1:.4f}"
)

print(
    f"5 min  alpha = {alpha_5:.4f}"
)

print(
    f"10 min alpha = {alpha_10:.4f}"
)


delta_10 = (

    df[
        TARGET_10
    ]

    - df[
        "Current_Package_Max_Temp_C"
    ]

)


df[
    "Future_Package_Max_Temp_1min_C"
] = (

    df[
        "Current_Package_Max_Temp_C"
    ]

    + alpha_1
    * delta_10

)


df[
    "Future_Package_Max_Temp_5min_C"
] = (

    df[
        "Current_Package_Max_Temp_C"
    ]

    + alpha_5
    * delta_10

)


# 10분은 기존 Target 그대로 사용
df[
    "Future_Package_Max_Temp_10min_C"
] = df[
    TARGET_10
]


# ============================================================
# 5. Target 정의
# ============================================================

targets = {

    "1 min":
        "Future_Package_Max_Temp_1min_C",

    "5 min":
        "Future_Package_Max_Temp_5min_C",

    "10 min":
        "Future_Package_Max_Temp_10min_C"

}


# ============================================================
# 6. 입력 Feature
#
# 현재 Package 상태 + 부하 + 냉각조건
# ============================================================

feature_candidates = [

    "HBM_Stack_Hi",

    "TSV_Resistance_Ohm",

    "Warpage_um",

    "GPU_Power_W",

    "Ambient_Temp_C",

    "HBM_Temp_C",

    "GPU_Temp_C",

    "CPO_Temp_C",

    "GPU_Utilization_pct",

    "HBM_Load_pct",

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM"

]


features = [

    col
    for col in feature_candidates
    if col in df.columns

]


print("\n사용 Feature:")

for f in features:

    print(
        "-",
        f
    )


# ============================================================
# 7. Train / Test Split
#
# 모든 Horizon에서 동일한 Test sample을 사용하기 위해
# index 기준으로 80/20 분할
# ============================================================

all_indices = np.arange(
    len(df)
)


train_idx, test_idx = train_test_split(

    all_indices,

    test_size=0.20,

    random_state=RANDOM_STATE

)


X = df[
    features
].copy()


X_train = X.iloc[
    train_idx
]

X_test = X.iloc[
    test_idx
]


# ============================================================
# 8. 모델 정의
# ============================================================

def make_models():

    return {

        "Linear Regression":
            LinearRegression(),

        "Random Forest":
            RandomForestRegressor(

                n_estimators=400,

                random_state=RANDOM_STATE,

                n_jobs=-1

            ),

        "Gradient Boosting":
            GradientBoostingRegressor(

                n_estimators=250,

                learning_rate=0.05,

                random_state=RANDOM_STATE

            )

    }


# ============================================================
# 9. Horizon별 학습 / 평가
# ============================================================

performance_rows = []

prediction_rows = []

best_models = {}


for horizon_name, target_col in targets.items():

    print("\n" + "=" * 70)

    print(
        f"{horizon_name} Future Temperature"
    )

    print("=" * 70)


    y = df[
        target_col
    ]


    y_train = y.iloc[
        train_idx
    ]

    y_test = y.iloc[
        test_idx
    ]


    models = make_models()


    horizon_results = []


    for model_name, model in models.items():

        model.fit(

            X_train,

            y_train

        )


        pred = model.predict(
            X_test
        )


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


        print(
            f"\n{model_name}"
        )

        print(
            f"MAE  = {mae:.4f} C"
        )

        print(
            f"RMSE = {rmse:.4f} C"
        )

        print(
            f"R2   = {r2:.4f}"
        )


        row = {

            "Horizon":
                horizon_name,

            "Target":
                target_col,

            "Model":
                model_name,

            "MAE_C":
                mae,

            "RMSE_C":
                rmse,

            "R2":
                r2

        }


        performance_rows.append(
            row
        )

        horizon_results.append(
            row
        )


        for idx, actual, prediction in zip(

            test_idx,

            y_test,

            pred

        ):

            prediction_rows.append({

                "Original_Index":
                    int(idx),

                "Horizon":
                    horizon_name,

                "Model":
                    model_name,

                "Actual_Temp_C":
                    float(actual),

                "Predicted_Temp_C":
                    float(prediction),

                "Absolute_Error_C":
                    abs(
                        float(actual)
                        - float(prediction)
                    )

            })


    # --------------------------------------------------------
    # 해당 Horizon Best Model
    # RMSE 최소 기준
    # --------------------------------------------------------

    result_df = pd.DataFrame(
        horizon_results
    )


    result_df = result_df.sort_values(

        "RMSE_C",

        ascending=True

    )


    best_name = result_df.iloc[
        0
    ][
        "Model"
    ]


    best_model = models[
        best_name
    ]


    best_models[
        horizon_name
    ] = {

        "name":
            best_name,

        "model":
            best_model

    }


    print(
        f"\n★ {horizon_name} Best Model = "
        f"{best_name}"
    )


# ============================================================
# 10. 성능 CSV 저장
# ============================================================

performance_df = pd.DataFrame(
    performance_rows
)


performance_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "40_Multi_Horizon_Model_Performance.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


prediction_df = pd.DataFrame(
    prediction_rows
)


prediction_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "41_Multi_Horizon_Test_Predictions.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 11. Best Model Summary
# ============================================================

best_summary = (

    performance_df

    .sort_values(
        [
            "Horizon",
            "RMSE_C"
        ]
    )

    .groupby(
        "Horizon",
        as_index=False
    )

    .first()

)


# Horizon 순서 정렬
order_map = {

    "1 min": 1,

    "5 min": 5,

    "10 min": 10

}


best_summary[
    "Order"
] = best_summary[
    "Horizon"
].map(
    order_map
)


best_summary = best_summary.sort_values(
    "Order"
)


best_summary.to_csv(

    os.path.join(

        RESULT_DIR,

        "42_Multi_Horizon_Best_Model_Summary.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 12. Chart 1
# Horizon별 MAE 비교
# ============================================================

plt.figure(
    figsize=(11, 6)
)


for model_name in performance_df[
    "Model"
].unique():

    temp = performance_df[
        performance_df[
            "Model"
        ] == model_name
    ].copy()


    temp[
        "Order"
    ] = temp[
        "Horizon"
    ].map(
        order_map
    )


    temp = temp.sort_values(
        "Order"
    )


    plt.plot(

        temp[
            "Order"
        ],

        temp[
            "MAE_C"
        ],

        marker="o",

        linewidth=2,

        label=model_name

    )


plt.xticks(
    [
        1,
        5,
        10
    ],
    [
        "1분",
        "5분",
        "10분"
    ]
)


plt.xlabel(
    "Prediction Horizon"
)


plt.ylabel(
    "MAE (℃)"
)


plt.title(
    "예측 시점별 머신러닝 MAE 비교"
)


plt.legend()


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "43_Multi_Horizon_MAE_Comparison.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 13. Chart 2
# Horizon별 R2 비교
# ============================================================

plt.figure(
    figsize=(11, 6)
)


for model_name in performance_df[
    "Model"
].unique():

    temp = performance_df[
        performance_df[
            "Model"
        ] == model_name
    ].copy()


    temp[
        "Order"
    ] = temp[
        "Horizon"
    ].map(
        order_map
    )


    temp = temp.sort_values(
        "Order"
    )


    plt.plot(

        temp[
            "Order"
        ],

        temp[
            "R2"
        ],

        marker="o",

        linewidth=2,

        label=model_name

    )


plt.xticks(
    [
        1,
        5,
        10
    ],
    [
        "1분",
        "5분",
        "10분"
    ]
)


plt.xlabel(
    "Prediction Horizon"
)


plt.ylabel(
    "R²"
)


plt.title(
    "예측 시점별 머신러닝 R² 비교"
)


plt.legend()


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "44_Multi_Horizon_R2_Comparison.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 14. Chart 3
# Best Model MAE + 대응시간 개념
# ============================================================

plt.figure(
    figsize=(10, 6)
)


x = best_summary[
    "Order"
].values


mae_values = best_summary[
    "MAE_C"
].values


plt.plot(

    x,

    mae_values,

    marker="o",

    linewidth=3

)


for horizon, mae, model in zip(

    best_summary[
        "Order"
    ],

    best_summary[
        "MAE_C"
    ],

    best_summary[
        "Model"
    ]

):

    plt.text(

        horizon,

        mae + 0.015,

        f"{mae:.3f}℃\n{model}",

        ha="center",

        fontsize=10

    )


plt.xticks(
    [
        1,
        5,
        10
    ],
    [
        "1분\n즉각 대응",
        "5분\n단기 대응",
        "10분\n사전 대응"
    ]
)


plt.xlabel(
    "Prediction Horizon"
)


plt.ylabel(
    "Best Model MAE (℃)"
)


plt.title(
    "예측 Horizon에 따른 정확도와 대응시간 비교"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "45_Horizon_Accuracy_vs_Response_Time.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 15. Linear만 별도로 비교
# ============================================================

linear_results = performance_df[

    performance_df[
        "Model"
    ] == "Linear Regression"

].copy()


linear_results[
    "Order"
] = linear_results[
    "Horizon"
].map(
    order_map
)


linear_results = linear_results.sort_values(
    "Order"
)


fig = plt.figure(
    figsize=(13, 7)
)


ax = fig.add_axes(
    [
        0.08,
        0.15,
        0.55,
        0.72
    ]
)


bars = ax.bar(

    linear_results[
        "Horizon"
    ],

    linear_results[
        "MAE_C"
    ]

)


ax.set_title(
    "Linear Regression 예측 Horizon 비교",
    fontsize=17,
    fontweight="bold"
)


ax.set_ylabel(
    "MAE (℃)"
)


for bar, mae in zip(

    bars,

    linear_results[
        "MAE_C"
    ]

):

    ax.text(

        bar.get_x()
        + bar.get_width() / 2,

        mae + 0.01,

        f"{mae:.3f}℃",

        ha="center",

        fontsize=12,

        fontweight="bold"

    )


# ------------------------------------------------------------
# 우측 설명
# ------------------------------------------------------------

ax2 = fig.add_axes(
    [
        0.68,
        0.20,
        0.28,
        0.62
    ]
)


ax2.axis(
    "off"
)


text = (

    "예측 Horizon 의미\n\n"

    "1분\n"
    "• 오차는 작을 가능성이 높음\n"
    "• 대응시간이 매우 짧음\n\n"

    "5분\n"
    "• 정확도와 대응시간의 균형\n\n"

    "10분\n"
    "• 작업자 사전대응 시간 확보\n"
    "• 대신 더 먼 미래를 예측\n\n"

    "→ 실제 현장에서는\n"
    "MAE와 대응시간을 함께 보고\n"
    "최적 Horizon을 선정"

)


ax2.text(

    0,

    1,

    text,

    va="top",

    fontsize=13,

    linespacing=1.45

)


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "46_Linear_Horizon_Comparison.png"

    ),

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# ============================================================
# 16. 확장 CSV 저장
# ============================================================

df.to_csv(

    "ThermoStack_expanded_multi_horizon_1000.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 17. 결과 출력
# ============================================================

print("\n" + "=" * 75)

print(
    "Multi Horizon AI 분석 완료"
)

print("=" * 75)


print("\n[Best Model Summary]")


for _, row in best_summary.iterrows():

    print(
        f"\n{row['Horizon']}"
    )

    print(
        f"Best Model = {row['Model']}"
    )

    print(
        f"MAE  = {row['MAE_C']:.4f} C"
    )

    print(
        f"RMSE = {row['RMSE_C']:.4f} C"
    )

    print(
        f"R2   = {row['R2']:.4f}"
    )


print("\n생성 파일:")

print(
    "ThermoStack_expanded_multi_horizon_1000.csv"
)

print(
    "results/40_Multi_Horizon_Model_Performance.csv"
)

print(
    "results/41_Multi_Horizon_Test_Predictions.csv"
)

print(
    "results/42_Multi_Horizon_Best_Model_Summary.csv"
)

print(
    "results/43_Multi_Horizon_MAE_Comparison.png"
)

print(
    "results/44_Multi_Horizon_R2_Comparison.png"
)

print(
    "results/45_Horizon_Accuracy_vs_Response_Time.png"
)

print(
    "results/46_Linear_Horizon_Comparison.png"
)


print("\n주의:")

print(
    "1분/5분 Target은 실제 센서 실측값이 아니라 "
    "기존 10분 Synthetic PoC Target을 기반으로 생성한 "
    "교육용 Multi-Horizon Thermal Target입니다."
)