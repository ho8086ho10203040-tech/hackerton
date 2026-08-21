import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 0. 한글 폰트
# ============================================================

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. 파일 설정
# ============================================================

DATA_FILE = "ThermoStack_expanded_1000.csv"

MODEL_FILE = "ThermoStack_Temperature_Model.joblib"

SELECTED_LOT_FILE = os.path.join(
    "results",
    "24_Selected_WhatIf_Lot.csv"
)

RESULT_DIR = "results"

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


print("=" * 78)
print("ThermoStack - TSV Diameter Design Optimization")
print("=" * 78)


# ============================================================
# 2. 데이터 / 모델 불러오기
# ============================================================

df = pd.read_csv(
    DATA_FILE
)

model_package = joblib.load(
    MODEL_FILE
)

model = model_package["model"]
features = model_package["features"]

print("\nAI Model:")
print(
    model_package["best_model_name"]
)

print("\nTarget:")
print(
    model_package["target"]
)


# ============================================================
# 3. 필요한 컬럼 확인
# ============================================================

required_columns = [
    "Lot_ID",
    "Wafer_ID",
    "TSV_Diameter_um",
    "TSV_Resistance_Ohm"
]

for col in required_columns:

    if col not in df.columns:

        raise ValueError(
            f"{col} 컬럼이 없습니다."
        )


if "TSV_Resistance_Ohm" not in features:

    raise ValueError(
        "현재 저장된 미래온도 AI 모델에 "
        "TSV_Resistance_Ohm이 Feature로 들어있지 않습니다."
    )


# ============================================================
# 4. 대표 고위험 Lot 선택
#
# 06에서 이미 선정했던 Lot을 사용
# ============================================================

if os.path.exists(
    SELECTED_LOT_FILE
):

    selected = pd.read_csv(
        SELECTED_LOT_FILE
    )

    lot_id = selected.iloc[0][
        "Lot_ID"
    ]

    wafer_id = selected.iloc[0][
        "Wafer_ID"
    ]


    matches = df[
        (
            df["Lot_ID"]
            == lot_id
        )
        &
        (
            df["Wafer_ID"]
            == wafer_id
        )
    ]


    if len(matches) == 0:

        raise ValueError(
            "선택 Lot을 원본 데이터에서 찾지 못했습니다."
        )


    base_row = matches.iloc[
        0
    ].copy()


else:

    # 파일이 없다면
    # HBM Temp가 가장 높은 Lot 사용

    base_row = df.sort_values(
        "HBM_Temp_C",
        ascending=False
    ).iloc[0].copy()

    lot_id = base_row[
        "Lot_ID"
    ]

    wafer_id = base_row[
        "Wafer_ID"
    ]


print("\nSelected Lot")
print(
    "Lot   =",
    lot_id
)

print(
    "Wafer =",
    wafer_id
)


# ============================================================
# 5. 현재 TSV 기준값
# ============================================================

current_diameter = float(
    base_row[
        "TSV_Diameter_um"
    ]
)

current_resistance = float(
    base_row[
        "TSV_Resistance_Ohm"
    ]
)


print("\n현재 TSV")

print(
    f"Diameter   = "
    f"{current_diameter:.3f} um"
)

print(
    f"Resistance = "
    f"{current_resistance:.6f} Ohm"
)


# ============================================================
# 6. 현재 조건의 10분 후 온도 예측
# ============================================================

base_input = pd.DataFrame(
    [
        base_row[
            features
        ].to_dict()
    ],
    columns=features
)


current_pred_temp = float(
    model.predict(
        base_input
    )[0]
)


print(
    f"Current predicted future temp = "
    f"{current_pred_temp:.3f} C"
)


# ============================================================
# 7. TSV Diameter 후보 생성
#
# 현재 데이터 범위 근처에서 탐색
# 너무 과한 외삽을 피하기 위해 범위 제한
# ============================================================

data_min = float(
    df[
        "TSV_Diameter_um"
    ].min()
)

data_max = float(
    df[
        "TSV_Diameter_um"
    ].max()
)


# 데이터 범위보다 약간 넓게 탐색 가능
diameter_min = max(
    3.5,
    data_min
)

diameter_max = min(
    8.0,
    data_max
)


# 만약 원본 데이터 범위가 너무 좁다면
# 현재값 ± 30%로 확장
if (
    diameter_max
    - diameter_min
    < 1.0
):

    diameter_min = max(
        3.0,
        current_diameter * 0.70
    )

    diameter_max = min(
        9.0,
        current_diameter * 1.30
    )


diameter_candidates = np.linspace(
    diameter_min,
    diameter_max,
    100
)


print("\nTSV Diameter 탐색 범위")

print(
    f"{diameter_min:.3f} ~ "
    f"{diameter_max:.3f} um"
)


# ============================================================
# 8. Diameter → Resistance 물리식
#
# R = rho * L / A
#
# 같은 재료(Cu), 같은 길이 L이라고 가정하면:
#
# R ∝ 1 / A
#
# 원형 TSV:
# A ∝ d²
#
# 따라서:
# R_new = R_current * (d_current / d_new)²
#
# ★ 실제 실측 모델이 아니라 Physics-informed PoC
# ============================================================

predicted_resistance = (

    current_resistance

    * (

        current_diameter
        / diameter_candidates

    ) ** 2

)


# ============================================================
# 9. 각 Diameter Scenario 생성
# ============================================================

scenario_features = pd.DataFrame(
    [
        base_row[
            features
        ].to_dict()
    ]
    * len(
        diameter_candidates
    ),
    columns=features
)


# 다른 변수는 전부 그대로 두고
# TSV Resistance만 물리식 계산값으로 변경
scenario_features[
    "TSV_Resistance_Ohm"
] = predicted_resistance


# ============================================================
# 10. 기존 Linear Regression으로
# 각 직경별 10분 후 최고온도 예측
# ============================================================

predicted_future_temp = model.predict(
    scenario_features
)


# ============================================================
# 11. Joule Heating Index
#
# 실제 전류값이 없으므로
# P = I²R에서 I가 동일하다고 가정
#
# Relative Joule Heat
# = R_new / R_current
#
# 현재 조건 = 1.0
# ============================================================

joule_heat_ratio = (

    predicted_resistance
    / current_resistance

)


joule_heat_reduction_pct = (

    1
    - joule_heat_ratio

) * 100


# ============================================================
# 12. TSV Area Penalty
#
# TSV가 굵어질수록 저항은 줄지만
# 면적 / 응력 / 제조부담 증가
#
# 원형 면적 ∝ d²
#
# 현재 직경 대비 면적 증가 비율 계산
# ============================================================

area_ratio = (

    diameter_candidates
    / current_diameter

) ** 2


area_increase_pct = (

    area_ratio
    - 1

) * 100


# 음수일 경우 0
# 즉 작은 TSV는 여기서는 면적 Penalty 없음
area_penalty = np.clip(

    area_increase_pct,

    0,

    None

)


# ============================================================
# 13. Thermal Score
#
# 온도가 낮을수록 좋음
#
# 후보들 사이에서 0~100 정규화
# ============================================================

temp_min = predicted_future_temp.min()

temp_max = predicted_future_temp.max()


if temp_max == temp_min:

    thermal_score = np.zeros(
        len(
            predicted_future_temp
        )
    )

else:

    thermal_score = (

        (
            predicted_future_temp
            - temp_min
        )

        / (
            temp_max
            - temp_min
        )

        * 100

    )


# ============================================================
# 14. Area Score
#
# 너무 굵은 TSV의
# 면적 / 제조 / 응력 부담을 단순 Penalty로 표현
#
# 교육용 PoC
# ============================================================

if area_penalty.max() == 0:

    area_score = np.zeros(
        len(
            area_penalty
        )
    )

else:

    area_score = (

        area_penalty
        / area_penalty.max()
        * 100

    )


# ============================================================
# 15. 최종 Design Objective
#
# 70% Thermal
# 30% Area / Design burden
#
# 낮을수록 좋음
#
# 가중치는 PoC 설정이며
# 실제 제품에서는 검증 필요
# ============================================================

THERMAL_WEIGHT = 0.70

AREA_WEIGHT = 0.30


design_objective = (

    THERMAL_WEIGHT
    * thermal_score

    +

    AREA_WEIGHT
    * area_score

)


# ============================================================
# 16. 결과 DataFrame
# ============================================================

result_df = pd.DataFrame({

    "TSV_Diameter_um":
        diameter_candidates,

    "Predicted_TSV_Resistance_Ohm":
        predicted_resistance,

    "Relative_Joule_Heat":
        joule_heat_ratio,

    "Joule_Heat_Reduction_pct":
        joule_heat_reduction_pct,

    "Predicted_Future_Max_Temp_C":
        predicted_future_temp,

    "TSV_Area_Ratio":
        area_ratio,

    "Area_Increase_pct":
        area_increase_pct,

    "Thermal_Score":
        thermal_score,

    "Area_Score":
        area_score,

    "Design_Objective":
        design_objective

})


# ============================================================
# 17. Thermal-only 최적 직경
#
# 온도만 보면 보통 가장 굵은 TSV가 선택될 가능성이 높음
# ============================================================

thermal_best_idx = result_df[
    "Predicted_Future_Max_Temp_C"
].idxmin()


thermal_best = result_df.loc[
    thermal_best_idx
]


# ============================================================
# 18. Balanced Design 최적 직경
#
# 온도 + 면적부담 고려
# ============================================================

balanced_best_idx = result_df[
    "Design_Objective"
].idxmin()


balanced_best = result_df.loc[
    balanced_best_idx
]


print("\n" + "=" * 78)
print("TSV OPTIMIZATION RESULT")
print("=" * 78)


print("\n[CURRENT]")

print(
    f"Diameter   = "
    f"{current_diameter:.3f} um"
)

print(
    f"Resistance = "
    f"{current_resistance:.6f} Ohm"
)

print(
    f"Future Temp = "
    f"{current_pred_temp:.3f} C"
)


print("\n[THERMAL ONLY BEST]")

print(
    f"Diameter   = "
    f"{thermal_best['TSV_Diameter_um']:.3f} um"
)

print(
    f"Resistance = "
    f"{thermal_best['Predicted_TSV_Resistance_Ohm']:.6f} Ohm"
)

print(
    f"Future Temp = "
    f"{thermal_best['Predicted_Future_Max_Temp_C']:.3f} C"
)

print(
    f"Joule Heat Reduction = "
    f"{thermal_best['Joule_Heat_Reduction_pct']:.2f} %"
)


print("\n[BALANCED DESIGN BEST]")

print(
    f"Diameter   = "
    f"{balanced_best['TSV_Diameter_um']:.3f} um"
)

print(
    f"Resistance = "
    f"{balanced_best['Predicted_TSV_Resistance_Ohm']:.6f} Ohm"
)

print(
    f"Future Temp = "
    f"{balanced_best['Predicted_Future_Max_Temp_C']:.3f} C"
)

print(
    f"Joule Heat Reduction = "
    f"{balanced_best['Joule_Heat_Reduction_pct']:.2f} %"
)

print(
    f"Area Increase = "
    f"{balanced_best['Area_Increase_pct']:.2f} %"
)

print(
    f"Design Objective = "
    f"{balanced_best['Design_Objective']:.2f}"
)


# ============================================================
# 19. CSV 저장
# ============================================================

result_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "47_TSV_Diameter_Optimization_All.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


summary_df = pd.DataFrame({

    "Condition": [

        "CURRENT",

        "THERMAL_ONLY_BEST",

        "BALANCED_BEST"

    ],

    "TSV_Diameter_um": [

        current_diameter,

        thermal_best[
            "TSV_Diameter_um"
        ],

        balanced_best[
            "TSV_Diameter_um"
        ]

    ],

    "TSV_Resistance_Ohm": [

        current_resistance,

        thermal_best[
            "Predicted_TSV_Resistance_Ohm"
        ],

        balanced_best[
            "Predicted_TSV_Resistance_Ohm"
        ]

    ],

    "Future_Max_Temp_C": [

        current_pred_temp,

        thermal_best[
            "Predicted_Future_Max_Temp_C"
        ],

        balanced_best[
            "Predicted_Future_Max_Temp_C"
        ]

    ]

})


summary_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "48_TSV_Optimization_Summary.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 20. Chart 1
# TSV Diameter vs Resistance
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Predicted_TSV_Resistance_Ohm"
    ],

    linewidth=2.5

)


plt.scatter(

    [
        current_diameter
    ],

    [
        current_resistance
    ],

    s=120,

    marker="x",

    label="현재 TSV"

)


plt.scatter(

    [
        balanced_best[
            "TSV_Diameter_um"
        ]
    ],

    [
        balanced_best[
            "Predicted_TSV_Resistance_Ohm"
        ]
    ],

    s=150,

    marker="*",

    label="Balanced Best"

)


plt.xlabel(
    "TSV Diameter (um)"
)

plt.ylabel(
    "TSV Resistance (Ohm)"
)

plt.title(
    "TSV 직경 증가 → TSV 저항 감소"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "49_TSV_Diameter_vs_Resistance.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 21. Chart 2
# TSV Diameter vs Future Temperature
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Predicted_Future_Max_Temp_C"
    ],

    linewidth=2.5

)


plt.scatter(

    [
        current_diameter
    ],

    [
        current_pred_temp
    ],

    s=120,

    marker="x",

    label="현재 조건"

)


plt.scatter(

    [
        balanced_best[
            "TSV_Diameter_um"
        ]
    ],

    [
        balanced_best[
            "Predicted_Future_Max_Temp_C"
        ]
    ],

    s=160,

    marker="*",

    label="Balanced Best"

)


plt.xlabel(
    "TSV Diameter (um)"
)

plt.ylabel(
    "Predicted 10-min Future Max Temp (C)"
)

plt.title(
    "TSV 직경 변화에 따른 미래 최고온도 예측"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "50_TSV_Diameter_vs_Future_Temperature.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 22. Chart 3
# Joule Heating 감소
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Joule_Heat_Reduction_pct"
    ],

    linewidth=2.5

)


plt.axhline(
    0,
    linestyle="--"
)


plt.xlabel(
    "TSV Diameter (um)"
)

plt.ylabel(
    "Relative Joule Heating Reduction (%)"
)

plt.title(
    "TSV 직경 증가에 따른 Joule Heating 감소 효과"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "51_TSV_Diameter_vs_Joule_Heating.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 23. Chart 4
# Thermal vs Area Trade-off
# ============================================================

plt.figure(
    figsize=(10, 7)
)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Thermal_Score"
    ],

    label="Thermal Risk Score",

    linewidth=2.5

)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Area_Score"
    ],

    label="Area / Design Penalty",

    linewidth=2.5

)


plt.plot(

    result_df[
        "TSV_Diameter_um"
    ],

    result_df[
        "Design_Objective"
    ],

    label="Total Design Objective",

    linewidth=3

)


plt.axvline(

    balanced_best[
        "TSV_Diameter_um"
    ],

    linestyle="--",

    label=(
        "Balanced Best "
        f"{balanced_best['TSV_Diameter_um']:.2f} um"
    )

)


plt.xlabel(
    "TSV Diameter (um)"
)

plt.ylabel(
    "Normalized Score"
)

plt.title(
    "TSV Diameter Design Trade-off"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "52_TSV_Design_Tradeoff.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 24. Chart 5
# Current vs Optimized
# ============================================================

fig = plt.figure(
    figsize=(12, 7)
)


ax1 = fig.add_axes(
    [
        0.08,
        0.16,
        0.38,
        0.70
    ]
)


ax1.bar(

    [
        "Current",
        "Balanced Best"
    ],

    [
        current_resistance,
        balanced_best[
            "Predicted_TSV_Resistance_Ohm"
        ]
    ]

)


ax1.set_title(
    "TSV Resistance"
)

ax1.set_ylabel(
    "Ohm"
)


ax2 = fig.add_axes(
    [
        0.57,
        0.16,
        0.38,
        0.70
    ]
)


ax2.bar(

    [
        "Current",
        "Balanced Best"
    ],

    [
        current_pred_temp,
        balanced_best[
            "Predicted_Future_Max_Temp_C"
        ]
    ]

)


ax2.set_title(
    "10-min Future Max Temperature"
)

ax2.set_ylabel(
    "Temperature (C)"
)


fig.suptitle(

    "TSV Design Optimization - Current vs Recommended",

    fontsize=18,

    fontweight="bold"

)


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "53_TSV_Current_vs_Optimized.png"

    ),

    dpi=300,

    bbox_inches="tight"

)


plt.close()


# ============================================================
# 25. 완료
# ============================================================

print("\n" + "=" * 78)

print(
    "TSV Diameter Optimization 완료"
)

print("=" * 78)


print("\n생성 파일:")

print(
    "results/47_TSV_Diameter_Optimization_All.csv"
)

print(
    "results/48_TSV_Optimization_Summary.csv"
)

print(
    "results/49_TSV_Diameter_vs_Resistance.png"
)

print(
    "results/50_TSV_Diameter_vs_Future_Temperature.png"
)

print(
    "results/51_TSV_Diameter_vs_Joule_Heating.png"
)

print(
    "results/52_TSV_Design_Tradeoff.png"
)

print(
    "results/53_TSV_Current_vs_Optimized.png"
)


print("\n주의:")

print(
    "Diameter → Resistance 관계는 "
    "R ∝ 1/d² 물리식을 이용한 Physics-informed PoC입니다."
)

print(
    "Area/Design penalty 30%는 교육용 가중치이며 "
    "실제 TSV 설계 Spec이 아닙니다."
)