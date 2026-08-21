import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# ============================================================
# 0. 한글 폰트 설정
# ============================================================

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. 경로 설정
# ============================================================

RESULT_DIR = "results"

TEST_PRED_FILE = os.path.join(
    RESULT_DIR,
    "21_Temperature_Test_Predictions.csv"
)

SCENARIO_FILE = os.path.join(
    RESULT_DIR,
    "25_All_WhatIf_Scenarios.csv"
)

OPTIMIZED_FILE = os.path.join(
    RESULT_DIR,
    "27_Current_vs_Optimized.csv"
)

OUTPUT_FILE = os.path.join(
    RESULT_DIR,
    "39_Linear_사용과정_한눈에보기.png"
)


# ============================================================
# 2. 파일 존재 확인
# ============================================================

required_files = [
    TEST_PRED_FILE,
    SCENARIO_FILE,
    OPTIMIZED_FILE
]

for file in required_files:

    if not os.path.exists(file):

        raise FileNotFoundError(
            f"\n파일을 찾을 수 없습니다:\n{file}\n"
            "results 폴더 안의 파일명을 확인하세요."
        )


# ============================================================
# 3. CSV 불러오기
# ============================================================

pred_df = pd.read_csv(
    TEST_PRED_FILE
)

scenario_df = pd.read_csv(
    SCENARIO_FILE
)

optimization_df = pd.read_csv(
    OPTIMIZED_FILE
)


print("=" * 70)
print("CSV 로딩 완료")
print("=" * 70)

print("\n21 CSV 컬럼:")
print(
    pred_df.columns.tolist()
)

print("\n25 CSV 컬럼:")
print(
    scenario_df.columns.tolist()
)

print("\n27 CSV 컬럼:")
print(
    optimization_df.columns.tolist()
)


# ============================================================
# 4. Actual / Predicted 컬럼
#
# 네 실제 CSV 기준
# ============================================================

actual_col = (
    "Future_Package_Max_Temp_10min_C"
)

pred_col = (
    "AI_Predicted_Temp_C"
)


if actual_col not in pred_df.columns:

    raise ValueError(
        f"{actual_col} 컬럼이 없습니다."
    )


if pred_col not in pred_df.columns:

    raise ValueError(
        f"{pred_col} 컬럼이 없습니다."
    )


print("\nActual 컬럼:")
print(
    actual_col
)

print("\nPredicted 컬럼:")
print(
    pred_col
)


# ============================================================
# 5. Current / Optimized 데이터
# ============================================================

if "Condition" not in optimization_df.columns:

    raise ValueError(
        "27_Current_vs_Optimized.csv에 "
        "'Condition' 컬럼이 없습니다."
    )


current_rows = optimization_df[
    optimization_df[
        "Condition"
    ] == "CURRENT"
]


optimized_rows = optimization_df[
    optimization_df[
        "Condition"
    ] == "OPTIMIZED"
]


if len(current_rows) == 0:

    raise ValueError(
        "CURRENT 조건을 찾지 못했습니다."
    )


if len(optimized_rows) == 0:

    raise ValueError(
        "OPTIMIZED 조건을 찾지 못했습니다."
    )


current = current_rows.iloc[
    0
]

optimized = optimized_rows.iloc[
    0
]


current_temp = float(
    current[
        "Predicted_Future_Max_Temp_C"
    ]
)


optimized_temp = float(
    optimized[
        "Predicted_Future_Max_Temp_C"
    ]
)


temperature_reduction = (
    current_temp
    - optimized_temp
)


current_energy = float(
    current[
        "Cooling_Energy_Index"
    ]
)


optimized_energy = float(
    optimized[
        "Cooling_Energy_Index"
    ]
)


best_fan = int(
    optimized[
        "Fan_RPM"
    ]
)


best_coolant = float(
    optimized[
        "Coolant_Inlet_Temp_C"
    ]
)


best_flow = float(
    optimized[
        "Coolant_Flow_LPM"
    ]
)


# ============================================================
# 6. What-if Scenario 컬럼 확인
# ============================================================

scenario_required = [

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM",

    "Predicted_Future_Max_Temp_C"

]


for col in scenario_required:

    if col not in scenario_df.columns:

        raise ValueError(
            f"25_All_WhatIf_Scenarios.csv에 "
            f"{col} 컬럼이 없습니다."
        )


# ============================================================
# 7. Scenario 대표값 선정
#
# 900개 전부를 그림에 넣으면 너무 복잡하므로
# 높은 온도 / 중간 / 낮은 온도 / 최적 근처
# 몇 개만 대표로 표시
# ============================================================

scenario_sorted = (
    scenario_df
    .sort_values(
        "Predicted_Future_Max_Temp_C",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


total_scenarios = len(
    scenario_sorted
)


sample_indexes = [

    0,

    total_scenarios // 4,

    total_scenarios // 2,

    (total_scenarios * 3) // 4

]


samples = scenario_sorted.iloc[
    sample_indexes
].copy()


# ============================================================
# 8. Figure 생성
# ============================================================

fig = plt.figure(
    figsize=(18, 10)
)

fig.patch.set_facecolor(
    "white"
)


# ============================================================
# 9. 전체 제목
# ============================================================

fig.text(

    0.05,

    0.945,

    "Linear Regression으로 예측한 10분 후 온도를 "
    "어떻게 활용하는가?",

    fontsize=25,

    fontweight="bold"

)


fig.text(

    0.05,

    0.905,

    "모델 검증 → 현재 조건 미래온도 예측 → "
    "냉각조건 What-if → 같은 Linear 모델로 재예측 → "
    "온도·에너지 비교 → 추천조건 선정",

    fontsize=13

)


# ============================================================
# 10. STEP 1
# Actual vs Predicted
# ============================================================

ax1 = fig.add_axes(
    [
        0.06,
        0.42,
        0.36,
        0.41
    ]
)


actual = pred_df[
    actual_col
].values


predicted = pred_df[
    pred_col
].values


ax1.scatter(

    actual,

    predicted,

    alpha=0.65,

    s=35

)


min_val = min(
    actual.min(),
    predicted.min()
)


max_val = max(
    actual.max(),
    predicted.max()
)


ax1.plot(

    [
        min_val,
        max_val
    ],

    [
        min_val,
        max_val
    ],

    linestyle="--",

    linewidth=2

)


ax1.set_xlabel(
    "실제 10분 후 최고온도 (℃)",
    fontsize=12
)


ax1.set_ylabel(
    "Linear 예측온도 (℃)",
    fontsize=12
)


ax1.set_title(

    "STEP 1. Linear 모델 검증\n"
    "실제값 vs 예측값",

    fontsize=16,

    fontweight="bold"

)


ax1.grid(
    alpha=0.25
)


# ============================================================
# 11. Linear 모델 성능
# ============================================================

fig.text(

    0.065,

    0.275,

    "Linear Regression 성능",

    fontsize=15,

    fontweight="bold",

    color="#1F5FBF"

)


fig.text(

    0.065,

    0.18,

    "MAE  = 0.7149 ℃\n"
    "RMSE = 0.8861 ℃\n"
    "R²   = 0.9828\n\n"
    "→ 이 예측모델을 What-if에 사용할 수 있는지 검증",

    fontsize=13,

    bbox=dict(

        boxstyle="round,pad=0.6",

        facecolor="#F3F7FC",

        edgecolor="#B9C8D8"

    )

)


# ============================================================
# 12. 가운데 화살표
# ============================================================

arrow1 = FancyArrowPatch(

    (
        0.43,
        0.61
    ),

    (
        0.49,
        0.61
    ),

    transform=fig.transFigure,

    arrowstyle="->",

    mutation_scale=28,

    linewidth=3

)


fig.patches.append(
    arrow1
)


fig.text(

    0.455,

    0.655,

    "검증된\nLinear 재사용",

    ha="center",

    fontsize=14,

    fontweight="bold"

)


# ============================================================
# 13. STEP 2
# 현재 조건 유지 시 미래온도
# ============================================================

ax2 = fig.add_axes(
    [
        0.50,
        0.56,
        0.20,
        0.27
    ]
)


ax2.axis(
    "off"
)


current_box = FancyBboxPatch(

    (
        0.02,
        0.04
    ),

    0.96,

    0.90,

    boxstyle="round,pad=0.03",

    facecolor="#FFF3F3",

    edgecolor="#D9534F",

    linewidth=2

)


ax2.add_patch(
    current_box
)


ax2.text(

    0.5,

    0.84,

    "STEP 2. 현재 조건 유지",

    ha="center",

    fontsize=15,

    fontweight="bold"

)


ax2.text(

    0.5,

    0.68,

    "현재 Lot 조건",

    ha="center",

    fontsize=12

)


ax2.text(

    0.5,

    0.54,

    "↓",

    ha="center",

    fontsize=18

)


ax2.text(

    0.5,

    0.43,

    "Linear Regression",

    ha="center",

    fontsize=12

)


ax2.text(

    0.5,

    0.29,

    "↓",

    ha="center",

    fontsize=18

)


ax2.text(

    0.5,

    0.15,

    f"{current_temp:.3f} ℃",

    ha="center",

    fontsize=21,

    fontweight="bold",

    color="#C62828"

)


# ============================================================
# 14. STEP 3~4
# What-if Scenario table
# ============================================================

ax3 = fig.add_axes(
    [
        0.73,
        0.43,
        0.24,
        0.40
    ]
)


ax3.axis(
    "off"
)


ax3.set_title(

    "STEP 3~4. 냉각조건 변경 후\n"
    "같은 Linear로 다시 예측",

    fontsize=16,

    fontweight="bold",

    pad=15

)


scenario_rows = []


for i, (_, row) in enumerate(

    samples.iterrows(),

    start=1

):

    scenario_rows.append(

        [

            f"조건 {i}",

            int(
                row[
                    "Fan_RPM"
                ]
            ),

            f"{row['Coolant_Inlet_Temp_C']:.1f}",

            f"{row['Coolant_Flow_LPM']:.2f}",

            f"{row['Predicted_Future_Max_Temp_C']:.2f}"

        ]

    )


scenario_rows.append(

    [

        "추천",

        best_fan,

        f"{best_coolant:.1f}",

        f"{best_flow:.2f}",

        f"{optimized_temp:.3f}"

    ]

)


columns = [

    "조건",

    "Fan\nRPM",

    "냉각수\n℃",

    "유량\nLPM",

    "10분 후\n예측 ℃"

]


table = ax3.table(

    cellText=scenario_rows,

    colLabels=columns,

    loc="center",

    cellLoc="center"

)


table.auto_set_font_size(
    False
)


table.set_fontsize(
    10
)


table.scale(
    1.10,
    2.0
)


# 추천행 강조
last_row = len(
    scenario_rows
)


for col_idx in range(
    len(
        columns
    )
):

    cell = table[
        last_row,
        col_idx
    ]

    cell.set_facecolor(
        "#EAF7EC"
    )

    cell.set_text_props(
        weight="bold"
    )


# ============================================================
# 15. STEP 3 설명
# ============================================================

fig.text(

    0.50,

    0.39,

    "여기서 중요한 점",

    fontsize=15,

    fontweight="bold",

    color="#E67E22"

)


fig.text(

    0.50,

    0.342,

    f"{current_temp:.3f}℃라는 첫 번째 예측값을 "
    "다시 Linear에 넣는 것이 아닙니다.",

    fontsize=13,

    fontweight="bold"

)


fig.text(

    0.50,

    0.273,

    "같은 Lot의 HBM 상태·부하·전력 등은 고정하고,\n"
    "Fan RPM / 냉각수 입구온도 / 냉각수 유량만 변경한 "
    "새로운 입력조건을 생성합니다.\n"
    "그 새로운 조건을 같은 Linear Regression에 넣어서 "
    "각 Scenario의 10분 후 온도를 새로 예측합니다.",

    fontsize=11.5,

    linespacing=1.5

)


# ============================================================
# 16. STEP 5
# Current vs Optimized 비교
# ============================================================

ax4 = fig.add_axes(
    [
        0.26,
        0.035,
        0.43,
        0.17
    ]
)


bars = ax4.bar(

    [
        "현재 조건",
        "추천 조건"
    ],

    [
        current_temp,
        optimized_temp
    ]

)


lower_limit = (
    min(
        current_temp,
        optimized_temp
    )
    - 1.5
)


upper_limit = (
    max(
        current_temp,
        optimized_temp
    )
    + 1.0
)


ax4.set_ylim(
    lower_limit,
    upper_limit
)


ax4.set_ylabel(
    "10분 후 최고온도 (℃)"
)


ax4.set_title(

    "STEP 5. 예측온도 + 냉각에너지를 비교해 "
    "최종조건 선정",

    fontsize=15,

    fontweight="bold"

)


for bar, value in zip(

    bars,

    [
        current_temp,
        optimized_temp
    ]

):

    ax4.text(

        bar.get_x()
        + bar.get_width() / 2,

        value + 0.08,

        f"{value:.3f} ℃",

        ha="center",

        fontsize=13,

        fontweight="bold"

    )


# ============================================================
# 17. 추천조건
# ============================================================

fig.text(

    0.74,

    0.165,

    "최종 추천조건",

    fontsize=16,

    fontweight="bold",

    color="#188038"

)


fig.text(

    0.74,

    0.058,

    f"Fan RPM         : {best_fan}\n"
    f"Coolant Temp    : {best_coolant:.1f} ℃\n"
    f"Coolant Flow    : {best_flow:.2f} LPM\n\n"
    f"예상 온도 감소 : {temperature_reduction:.3f} ℃\n"
    f"Energy Index    : {current_energy:.2f} → "
    f"{optimized_energy:.2f}",

    fontsize=12.5,

    bbox=dict(

        boxstyle="round,pad=0.6",

        facecolor="#EDF8EF",

        edgecolor="#77BD7A"

    )

)


# ============================================================
# 18. 최종 한 줄 요약
# ============================================================

fig.text(

    0.05,

    0.015,

    "핵심: Linear Regression = "
    "'10분 후 온도 계산기'. "
    "현재 조건과 900개의 가상 냉각조건을 같은 모델에 넣어 "
    "각 조건의 미래온도를 비교한 뒤 최적 운전조건을 선택합니다.",

    fontsize=12.5,

    fontweight="bold"

)


# ============================================================
# 19. 저장
# ============================================================

plt.savefig(

    OUTPUT_FILE,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# ============================================================
# 20. CMD 출력
# ============================================================

print("\n" + "=" * 70)

print(
    "Linear 활용 비교 차트 생성 완료"
)

print("=" * 70)


print("\n생성 파일:")

print(
    OUTPUT_FILE
)


print("\n현재 조건:")

print(
    f"{current_temp:.3f} C"
)


print("\n추천 조건:")

print(
    f"{optimized_temp:.3f} C"
)


print("\n예상 감소:")

print(
    f"{temperature_reduction:.3f} C"
)


print("\n추천 운전조건:")

print(
    f"Fan RPM      = {best_fan}"
)

print(
    f"Coolant Temp = {best_coolant:.1f} C"
)

print(
    f"Coolant Flow = {best_flow:.2f} LPM"
)


print("\n핵심 논리:")

print(
    "현재 미래온도 예측값을 다시 입력하는 것이 아니라,"
)

print(
    "냉각조건을 바꾼 새로운 입력값을 같은 Linear 모델에 넣어"
)

print(
    "각 조건의 10분 후 온도를 다시 예측합니다."
)