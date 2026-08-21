import os
import numpy as np
import pandas as pd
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


# ============================================================
# 0. 기본 설정
# ============================================================

print("=" * 70)
print("ThermoStack - AI Failure Probability Prediction")
print("=" * 70)

df = pd.read_csv("HBM_CPO_data.csv")

os.makedirs("results", exist_ok=True)


# ============================================================
# 1. Target 설정
# ============================================================

TARGET = "Failure_Probability"


# ============================================================
# 2. Feature 설정
#
# 주의:
# Failure_Probability를 직접 계산하거나
# 결과를 지나치게 직접 반영할 가능성이 있는
# Quality_Score / Yield_Result는 Feature에서 제외
# ============================================================

features = [

    "HBM_Stack_Hi",

    "TSV_Diameter_um",

    "Bonding_Temp_C",

    "Bonding_Pressure_MPa",

    "Underfill_Thickness_um",

    "Interposer_Thickness_um",

    "Warpage_um",

    "GPU_Power_W",

    "Laser_Power_W",

    "Ambient_Temp_C",

    "TSV_Resistance_Ohm",

    "HBM_Temp_C",

    "CPO_Temp_C",

    "Coupling_Loss_dB",

    "Optical_Loss_dB",

    "HBM_Bandwidth_GBps"

]


# 실제 CSV에 존재하는 컬럼만 사용
features = [
    col for col in features
    if col in df.columns
]


print("\n사용 Feature 수:", len(features))

print("\n사용 Feature:")

for feature in features:
    print(" -", feature)


# ============================================================
# 3. Feature / Target 데이터 생성
# ============================================================

model_df = df[
    features + [TARGET]
].dropna()

X = model_df[features]

y = model_df[TARGET]


print("\n전체 모델링 데이터:", X.shape)


# ============================================================
# 4. Train / Test 분리
#
# 80% = 학습
# 20% = 최종 평가
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42

)


print("Train 데이터:", X_train.shape)
print("Test 데이터 :", X_test.shape)


# ============================================================
# 5. AI 모델 정의
# ============================================================

models = {

    "Linear Regression":

        LinearRegression(),

    "Random Forest":

        RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":

        GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )

}


# ============================================================
# 6. 모델 학습 및 성능 평가
# ============================================================

results = []

predictions = {}

trained_models = {}


print("\n" + "=" * 70)
print("AI 모델 학습 시작")
print("=" * 70)


for name, model in models.items():

    print(f"\n{name} 학습 중...")

    # 모델 학습
    model.fit(
        X_train,
        y_train
    )

    # Test 데이터 예측
    pred = model.predict(
        X_test
    )

    # 평가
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

        "Model": name,

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2

    })

    predictions[name] = pred

    trained_models[name] = model


    print(f"MAE  = {mae:.5f}")
    print(f"RMSE = {rmse:.5f}")
    print(f"R2   = {r2:.5f}")


# ============================================================
# 7. 모델 성능 비교
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "R2",
    ascending=False
)


print("\n" + "=" * 70)
print("모델 성능 비교")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# CSV 저장
results_df.to_csv(

    "results/08_Model_Performance.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 8. Best Model 자동 선택
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]

best_prediction = predictions[
    best_model_name
]


print("\n최고 성능 모델:")
print(best_model_name)


# ============================================================
# 9. 모델 성능 비교 그래프
# ============================================================

plot_df = results_df.copy()

x = np.arange(
    len(plot_df)
)

width = 0.25


plt.figure(
    figsize=(10, 6)
)

plt.bar(
    x - width,
    plot_df["MAE"],
    width,
    label="MAE"
)

plt.bar(
    x,
    plot_df["RMSE"],
    width,
    label="RMSE"
)

plt.bar(
    x + width,
    plot_df["R2"],
    width,
    label="R2"
)

plt.xticks(
    x,
    plot_df["Model"],
    rotation=10
)

plt.ylabel("Score")

plt.title(
    "AI Model Performance Comparison"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    "results/08_Model_Performance.png",

    dpi=300
)

plt.close()


# ============================================================
# 10. Actual vs Predicted
# ============================================================

plt.figure(
    figsize=(8, 7)
)

plt.scatter(

    y_test,

    best_prediction,

    alpha=0.6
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

    [minimum, maximum],

    [minimum, maximum],

    linestyle="--"

)


plt.xlabel(
    "Actual Failure Probability"
)

plt.ylabel(
    "Predicted Failure Probability"
)

plt.title(
    f"Actual vs Predicted\n{best_model_name}"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    "results/09_Actual_vs_Predicted.png",

    dpi=300
)

plt.close()


# ============================================================
# 11. Feature Importance
# ============================================================

if hasattr(
    best_model,
    "feature_importances_"
):

    importance = pd.DataFrame({

        "Feature":

            features,

        "Importance":

            best_model.feature_importances_

    })

else:

    # Linear Regression이 Best인 경우
    importance = pd.DataFrame({

        "Feature":

            features,

        "Importance":

            np.abs(
                best_model.coef_
            )

    })


importance = importance.sort_values(

    "Importance",

    ascending=False

)


print("\n" + "=" * 70)
print("Feature Importance")
print("=" * 70)

print(
    importance.to_string(
        index=False
    )
)


importance.to_csv(

    "results/10_Feature_Importance.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 12. Feature Importance 그래프
# ============================================================

top_importance = importance.head(10)

plt.figure(
    figsize=(10, 7)
)

plt.barh(

    top_importance["Feature"][::-1],

    top_importance["Importance"][::-1]

)

plt.xlabel(
    "Importance"
)

plt.title(
    f"TOP 10 Feature Importance\n{best_model_name}"
)

plt.grid(
    axis="x",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    "results/10_Feature_Importance.png",

    dpi=300
)

plt.close()


# ============================================================
# 13. 전체 1000개 데이터에 AI 예측
# ============================================================

all_prediction = best_model.predict(
    df[features]
)


prediction_df = df.copy()

prediction_df[
    "AI_Predicted_Failure_Probability"
] = all_prediction


# 실제값과 AI 예측값 차이
prediction_df[
    "Prediction_Error"
] = (

    prediction_df[
        "Failure_Probability"
    ]

    -

    prediction_df[
        "AI_Predicted_Failure_Probability"
    ]

).abs()


# ============================================================
# 14. 고위험 Lot TOP 10
# ============================================================

high_risk = prediction_df.sort_values(

    "AI_Predicted_Failure_Probability",

    ascending=False

).head(10)


display_columns = [

    "Lot_ID",

    "Wafer_ID",

    "HBM_Stack_Hi",

    "HBM_Temp_C",

    "TSV_Resistance_Ohm",

    "Warpage_um",

    "CPO_Temp_C",

    "Optical_Loss_dB",

    "Failure_Probability",

    "AI_Predicted_Failure_Probability"

]


display_columns = [

    col for col in display_columns

    if col in high_risk.columns

]


print("\n" + "=" * 70)
print("AI 고위험 Lot TOP 10")
print("=" * 70)

print(

    high_risk[
        display_columns
    ].to_string(
        index=False
    )

)


# ============================================================
# 15. 전체 예측 결과 저장
# ============================================================

prediction_df.to_csv(

    "results/11_All_AI_Predictions.csv",

    index=False,

    encoding="utf-8-sig"

)


high_risk[
    display_columns
].to_csv(

    "results/12_High_Risk_Lot_TOP10.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 16. 완료
# ============================================================

print("\n" + "=" * 70)
print("AI 모델링 완료")
print("=" * 70)

print("""

results 폴더에 생성된 파일:

08_Model_Performance.csv
08_Model_Performance.png

09_Actual_vs_Predicted.png

10_Feature_Importance.csv
10_Feature_Importance.png

11_All_AI_Predictions.csv

12_High_Risk_Lot_TOP10.csv

""")

print("Best Model =", best_model_name)