import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split


# ============================================================
# 0. 기본 설정
# ============================================================

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_FILE = "HBM_CPO_data.csv"
RESULT_DIR = "results"

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ============================================================
# 1. 냉각 최적화 결과
# ============================================================

CURRENT_TEMP = 100.721
OPTIMIZED_TEMP = 98.968

TEMP_REDUCTION = (
    CURRENT_TEMP
    - OPTIMIZED_TEMP
)


# ============================================================
# 2. 데이터 불러오기
# ============================================================

df = pd.read_csv(
    DATA_FILE
)


required = [
    "HBM_Temp_C",
    "Yield_Result"
]


for col in required:

    if col not in df.columns:

        raise ValueError(
            f"{col} 컬럼이 없습니다."
        )


# ============================================================
# 3. Target 생성
#
# PASS = 1
# FAIL = 0
# ============================================================

df["Yield_PASS"] = (
    df["Yield_Result"]
    == "PASS"
).astype(int)


X = df[
    [
        "HBM_Temp_C"
    ]
]


y = df[
    "Yield_PASS"
]


# ============================================================
# 4. Train / Test 분리
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


# ============================================================
# 5. Logistic Regression 학습
# ============================================================

model = LogisticRegression()

model.fit(
    X_train,
    y_train
)


# ============================================================
# 6. 모델 성능 확인
# ============================================================

test_pred = model.predict(
    X_test
)

test_prob = model.predict_proba(
    X_test
)[:, 1]


accuracy = accuracy_score(
    y_test,
    test_pred
)


auc = roc_auc_score(
    y_test,
    test_prob
)


print("=" * 70)

print(
    "HBM Temperature → Yield Prediction"
)

print("=" * 70)


print(
    f"Accuracy = {accuracy:.4f}"
)

print(
    f"ROC-AUC  = {auc:.4f}"
)


# ============================================================
# 7. 현재 / 최적화 온도에서 PASS 확률 계산
# ============================================================

comparison_X = pd.DataFrame({

    "HBM_Temp_C": [

        CURRENT_TEMP,

        OPTIMIZED_TEMP

    ]

})


pass_probabilities = model.predict_proba(
    comparison_X
)[:, 1]


current_yield = float(
    pass_probabilities[0]
)

optimized_yield = float(
    pass_probabilities[1]
)


yield_improvement_pp = (

    optimized_yield
    - current_yield

) * 100


current_fail = (
    1
    - current_yield
)


optimized_fail = (
    1
    - optimized_yield
)


fail_reduction_pp = (

    current_fail
    - optimized_fail

) * 100


print("\n[현재 냉각조건]")

print(
    f"Temperature = {CURRENT_TEMP:.3f} C"
)

print(
    f"Predicted Yield = "
    f"{current_yield * 100:.2f} %"
)

print(
    f"Predicted Fail  = "
    f"{current_fail * 100:.2f} %"
)


print("\n[최적 냉각조건]")

print(
    f"Temperature = {OPTIMIZED_TEMP:.3f} C"
)

print(
    f"Predicted Yield = "
    f"{optimized_yield * 100:.2f} %"
)

print(
    f"Predicted Fail  = "
    f"{optimized_fail * 100:.2f} %"
)


print("\n[개선 효과]")

print(
    f"Temperature Reduction = "
    f"{TEMP_REDUCTION:.3f} C"
)

print(
    f"Yield Improvement = "
    f"+{yield_improvement_pp:.2f} %p"
)

print(
    f"Fail Reduction = "
    f"-{fail_reduction_pp:.2f} %p"
)


# ============================================================
# 8. 1000개 기준 예상 효과
# ============================================================

N = 1000


current_pass_count = (
    current_yield
    * N
)


optimized_pass_count = (
    optimized_yield
    * N
)


additional_pass = (

    optimized_pass_count
    - current_pass_count

)


print("\n[1000개 제품 가정]")

print(
    f"현재 예상 PASS = "
    f"{current_pass_count:.1f}"
)

print(
    f"최적화 예상 PASS = "
    f"{optimized_pass_count:.1f}"
)

print(
    f"추가 PASS 예상 = "
    f"{additional_pass:.1f}"
)


# ============================================================
# 9. 전체 Temperature → Yield Probability Curve
# ============================================================

temp_min = min(
    df["HBM_Temp_C"].min(),
    OPTIMIZED_TEMP
) - 1


temp_max = max(
    df["HBM_Temp_C"].max(),
    CURRENT_TEMP
) + 1


temp_range = np.linspace(

    temp_min,

    temp_max,

    300

)


curve_X = pd.DataFrame({

    "HBM_Temp_C":
        temp_range

})


yield_curve = model.predict_proba(
    curve_X
)[:, 1] * 100


plt.figure(
    figsize=(10, 6)
)


plt.plot(

    temp_range,

    yield_curve,

    linewidth=3,

    label="Predicted Yield Probability"

)


plt.scatter(

    [
        CURRENT_TEMP
    ],

    [
        current_yield * 100
    ],

    s=150,

    marker="x",

    label="Current"

)


plt.scatter(

    [
        OPTIMIZED_TEMP
    ],

    [
        optimized_yield * 100
    ],

    s=180,

    marker="*",

    label="Optimized"

)


plt.annotate(

    f"Current\n"
    f"{CURRENT_TEMP:.3f} C\n"
    f"Yield {current_yield * 100:.2f}%",

    (
        CURRENT_TEMP,
        current_yield * 100
    ),

    xytext=(-120, 30),

    textcoords="offset points",

    arrowprops=dict(
        arrowstyle="->"
    )

)


plt.annotate(

    f"Optimized\n"
    f"{OPTIMIZED_TEMP:.3f} C\n"
    f"Yield {optimized_yield * 100:.2f}%",

    (
        OPTIMIZED_TEMP,
        optimized_yield * 100
    ),

    xytext=(30, 40),

    textcoords="offset points",

    arrowprops=dict(
        arrowstyle="->"
    )

)


plt.xlabel(
    "HBM Temperature (C)"
)

plt.ylabel(
    "Predicted Yield / PASS Probability (%)"
)

plt.title(
    "HBM Temperature vs Predicted Yield"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "54_HBM_Temperature_vs_Predicted_Yield.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 10. Current vs Optimized Yield
# ============================================================

plt.figure(
    figsize=(8, 6)
)


labels = [

    "Current\n100.721 C",

    "Optimized\n98.968 C"

]


values = [

    current_yield * 100,

    optimized_yield * 100

]


bars = plt.bar(

    labels,

    values

)


plt.ylabel(
    "Predicted Yield (%)"
)


plt.title(
    "Cooling Optimization → Predicted Yield Improvement"
)


lower = min(
    values
) - 5


upper = max(
    values
) + 5


plt.ylim(
    lower,
    upper
)


for bar, value in zip(
    bars,
    values
):

    plt.text(

        bar.get_x()
        + bar.get_width() / 2,

        value + 0.4,

        f"{value:.2f}%",

        ha="center",

        fontsize=14,

        fontweight="bold"

    )


plt.text(

    0.5,

    upper - 1,

    f"Expected Improvement\n"
    f"+{yield_improvement_pp:.2f} %p",

    ha="center",

    fontsize=15,

    fontweight="bold"

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "55_Current_vs_Optimized_Yield.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 11. 온도 → 수율 → 불량 개선 Flow Chart
# ============================================================

fig, ax = plt.subplots(
    figsize=(13, 6)
)


ax.axis(
    "off"
)


ax.text(

    0.15,
    0.65,

    f"Current\n"
    f"{CURRENT_TEMP:.3f} C\n\n"
    f"Yield\n"
    f"{current_yield * 100:.2f}%",

    ha="center",
    va="center",

    fontsize=16,

    bbox=dict(
        boxstyle="round,pad=0.8",
        facecolor="#FFF2F2"
    )

)


ax.text(

    0.50,
    0.65,

    f"Cooling Optimization\n\n"
    f"Fan 4300 RPM\n"
    f"Coolant 17 C\n"
    f"Flow 2.10 LPM\n\n"
    f"Temperature -{TEMP_REDUCTION:.3f} C",

    ha="center",
    va="center",

    fontsize=15,

    bbox=dict(
        boxstyle="round,pad=0.8",
        facecolor="#F1F7FF"
    )

)


ax.text(

    0.85,
    0.65,

    f"Optimized\n"
    f"{OPTIMIZED_TEMP:.3f} C\n\n"
    f"Yield\n"
    f"{optimized_yield * 100:.2f}%",

    ha="center",
    va="center",

    fontsize=16,

    bbox=dict(
        boxstyle="round,pad=0.8",
        facecolor="#EDF8EF"
    )

)


ax.annotate(

    "",

    xy=(
        0.38,
        0.65
    ),

    xytext=(
        0.27,
        0.65
    ),

    arrowprops=dict(

        arrowstyle="->",

        linewidth=2

    )

)


ax.annotate(

    "",

    xy=(
        0.73,
        0.65
    ),

    xytext=(
        0.62,
        0.65
    ),

    arrowprops=dict(

        arrowstyle="->",

        linewidth=2

    )

)


ax.text(

    0.5,
    0.20,

    f"Expected Yield Improvement = "
    f"+{yield_improvement_pp:.2f} %p\n"
    f"1000개 기준 약 {additional_pass:.0f}개 PASS 증가 예상",

    ha="center",

    fontsize=17,

    fontweight="bold"

)


plt.title(

    "ThermoStack: Cooling Optimization to Yield Improvement",

    fontsize=19,

    fontweight="bold"

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "56_Cooling_to_Yield_Improvement_Flow.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 12. 결과 CSV 저장
# ============================================================

summary = pd.DataFrame({

    "Condition": [

        "CURRENT",

        "OPTIMIZED"

    ],

    "Temperature_C": [

        CURRENT_TEMP,

        OPTIMIZED_TEMP

    ],

    "Predicted_Yield_pct": [

        current_yield * 100,

        optimized_yield * 100

    ],

    "Predicted_Fail_pct": [

        current_fail * 100,

        optimized_fail * 100

    ]

})


summary.to_csv(

    os.path.join(

        RESULT_DIR,

        "57_Yield_Improvement_Summary.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 13. 완료
# ============================================================

print("\n" + "=" * 70)

print(
    "Yield Improvement Simulation 완료"
)

print("=" * 70)


print("\n생성 파일:")

print(
    "results/54_HBM_Temperature_vs_Predicted_Yield.png"
)

print(
    "results/55_Current_vs_Optimized_Yield.png"
)

print(
    "results/56_Cooling_to_Yield_Improvement_Flow.png"
)

print(
    "results/57_Yield_Improvement_Summary.csv"
)


print("\n주의:")

print(
    "본 결과는 Synthetic HBM PoC 데이터에서 "
    "HBM Temperature와 Yield_Result 관계를 학습한 "
    "예상 수율 개선 결과입니다."
)

print(
    "실제 FAB 수율 개선율로 해석하면 안 됩니다."
)