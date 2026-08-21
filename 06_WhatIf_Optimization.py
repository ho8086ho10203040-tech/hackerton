import os
import itertools
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. 기본 설정
# ============================================================

DATA_FILE = "ThermoStack_expanded_1000.csv"
MODEL_FILE = "ThermoStack_Temperature_Model.joblib"
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)


# ------------------------------------------------------------
# PoC 안전 기준
#
# 95℃ 이하를 우선적으로 안전조건으로 판단
# 실제 현장 적용 시 제품/패키지 Spec으로 변경해야 함
# ------------------------------------------------------------

SAFE_TEMP_C = 95.0


# ------------------------------------------------------------
# 최적화 가중치
#
# 온도 위험도 70%
# 냉각 에너지 30%
# ------------------------------------------------------------

THERMAL_WEIGHT = 0.70
ENERGY_WEIGHT = 0.30


print("=" * 78)
print("ThermoStack - 06 What-if Simulation & Cooling Optimization")
print("=" * 78)


# ============================================================
# 1. 데이터 불러오기
# ============================================================

df = pd.read_csv(DATA_FILE)

print(
    f"\n데이터:"
    f" {df.shape[0]} rows x"
    f" {df.shape[1]} columns"
)


# ============================================================
# 2. 05에서 저장한 AI 모델 불러오기
# ============================================================

model_package = joblib.load(
    MODEL_FILE
)

model = model_package[
    "model"
]

features = model_package[
    "features"
]

target = model_package[
    "target"
]

best_model_name = model_package[
    "best_model_name"
]


print("\nAI 모델 로딩 성공")

print(
    "Model =",
    best_model_name
)

print(
    "Target =",
    target
)


# ============================================================
# 3. Feature 확인
# ============================================================

missing_features = [

    feature
    for feature in features
    if feature not in df.columns

]


if missing_features:

    raise ValueError(
        f"필요한 Feature가 없습니다: {missing_features}"
    )


# ============================================================
# 4. 전체 Lot의 미래온도 AI 예측
# ============================================================

df[
    "AI_Predicted_Future_Max_Temp_C"
] = model.predict(

    df[
        features
    ]

)


# ============================================================
# 5. 대표 고위험 Lot 자동 선정
#
# 가장 극단적인 1개가 아니라
# AI 예측온도 상위 5% 수준의
# 대표 고온 Lot을 선택
#
# → 발표용 What-if 사례로 적합
# ============================================================

high_temp_reference = df[
    "AI_Predicted_Future_Max_Temp_C"
].quantile(
    0.95
)


selected_index = (

    df[
        "AI_Predicted_Future_Max_Temp_C"
    ]

    - high_temp_reference

).abs().idxmin()


base_row = df.loc[
    selected_index
].copy()


print("\n" + "=" * 78)
print("What-if 대상 Lot")
print("=" * 78)


print(
    "Lot ID            =",
    base_row["Lot_ID"]
)

print(
    "Wafer ID          =",
    base_row["Wafer_ID"]
)

print(
    "HBM Stack         =",
    base_row["HBM_Stack_Hi"],
    "Hi"
)

print(
    "Current HBM Temp  =",
    round(
        base_row["HBM_Temp_C"],
        2
    ),
    "C"
)

print(
    "Current GPU Temp  =",
    round(
        base_row["GPU_Temp_C"],
        2
    ),
    "C"
)

print(
    "Current CPO Temp  =",
    round(
        base_row["CPO_Temp_C"],
        2
    ),
    "C"
)


# ============================================================
# 6. Cooling Power 함수
#
# 04에서 사용한 것과 동일한 방식
# ============================================================

def calculate_cooling_power(
    fan_rpm,
    coolant_temp,
    flow_lpm
):

    fan_norm = np.clip(

        (
            fan_rpm
            - 2200
        )

        / (
            6200
            - 2200
        ),

        0,

        1

    )


    flow_norm = np.clip(

        (
            flow_lpm
            - 0.8
        )

        / (
            2.4
            - 0.8
        ),

        0,

        1

    )


    chiller_norm = np.clip(

        (
            24
            - coolant_temp
        )

        / (
            24
            - 17
        ),

        0,

        1

    )


    cooling_power = (

        45

        + 185
        * fan_norm ** 3

        + 125
        * flow_norm ** 2

        + 90
        * chiller_norm ** 2

    )


    return cooling_power


# ============================================================
# 7. Cooling Energy Index 함수
#
# 이론적 최소 45 W
# 이론적 최대 445 W
# ============================================================

def cooling_energy_index(
    cooling_power
):

    index = (

        (
            cooling_power
            - 45
        )

        / 400

        * 100

    )


    return np.clip(
        index,
        0,
        100
    )


# ============================================================
# 8. Thermal Risk 함수
#
# 75℃ 이하    → 위험도 0
# 105℃ 이상   → 위험도 100
#
# 교육용 PoC 스케일
# ============================================================

def thermal_risk_score(
    temperature
):

    risk = (

        (
            temperature
            - 75
        )

        / 30

        * 100

    )


    return np.clip(
        risk,
        0,
        100
    )


# ============================================================
# 9. 현재 상태 AI 예측
# ============================================================

current_input = pd.DataFrame(

    [
        base_row[
            features
        ].to_dict()
    ],

    columns=features

)


current_predicted_temp = float(

    model.predict(
        current_input
    )[0]

)


current_fan = float(
    base_row["Fan_RPM"]
)

current_coolant = float(
    base_row["Coolant_Inlet_Temp_C"]
)

current_flow = float(
    base_row["Coolant_Flow_LPM"]
)


current_cooling_power = (

    calculate_cooling_power(

        current_fan,

        current_coolant,

        current_flow

    )

)


current_energy_index = (

    cooling_energy_index(
        current_cooling_power
    )

)


current_thermal_risk = (

    thermal_risk_score(
        current_predicted_temp
    )

)


current_objective = (

    THERMAL_WEIGHT
    * current_thermal_risk

    +

    ENERGY_WEIGHT
    * current_energy_index

)


print("\n[현재 조건]")

print(
    f"Fan RPM           = "
    f"{current_fan:.0f}"
)

print(
    f"Coolant Temp      = "
    f"{current_coolant:.2f} C"
)

print(
    f"Coolant Flow      = "
    f"{current_flow:.3f} LPM"
)

print(
    f"Cooling Power     = "
    f"{current_cooling_power:.2f} W"
)

print(
    f"AI Future Temp    = "
    f"{current_predicted_temp:.3f} C"
)

print(
    f"Thermal Risk      = "
    f"{current_thermal_risk:.2f}"
)

print(
    f"Cooling Energy    = "
    f"{current_energy_index:.2f}"
)

print(
    f"Objective Score   = "
    f"{current_objective:.2f}"
)


# ============================================================
# 10. What-if 탐색 범위 설정
#
# 학습 데이터에서 실제 관찰된 범위를 기반으로 생성
# → 과도한 외삽 방지
# ============================================================

fan_min = int(

    np.floor(

        df[
            "Fan_RPM"
        ].min()

        / 100

    )

    * 100

)


fan_max = int(

    np.ceil(

        df[
            "Fan_RPM"
        ].max()

        / 100

    )

    * 100

)


fan_min = max(
    fan_min,
    2200
)

fan_max = min(
    fan_max,
    6200
)


coolant_min = (

    np.floor(

        df[
            "Coolant_Inlet_Temp_C"
        ].min()

        * 2

    )

    / 2

)


coolant_max = (

    np.ceil(

        df[
            "Coolant_Inlet_Temp_C"
        ].max()

        * 2

    )

    / 2

)


coolant_min = max(
    coolant_min,
    17.0
)

coolant_max = min(
    coolant_max,
    27.0
)


flow_min = (

    np.floor(

        df[
            "Coolant_Flow_LPM"
        ].min()

        * 10

    )

    / 10

)


flow_max = (

    np.ceil(

        df[
            "Coolant_Flow_LPM"
        ].max()

        * 10

    )

    / 10

)


flow_min = max(
    flow_min,
    0.8
)

flow_max = min(
    flow_max,
    2.4
)


# ============================================================
# 11. Scenario Option 생성
# ============================================================

fan_options = np.unique(

    np.round(

        np.linspace(

            fan_min,

            fan_max,

            9

        )

        / 100

    )

    * 100

).astype(int)


coolant_options = np.round(

    np.linspace(

        coolant_min,

        coolant_max,

        9

    ),

    2

)


flow_options = np.round(

    np.linspace(

        flow_min,

        flow_max,

        8

    ),

    3

)


# 현재 조건도 Scenario에 포함
fan_options = np.unique(

    np.append(

        fan_options,

        int(
            round(
                current_fan
            )
        )

    )

)


coolant_options = np.unique(

    np.append(

        coolant_options,

        round(
            current_coolant,
            2
        )

    )

)


flow_options = np.unique(

    np.append(

        flow_options,

        round(
            current_flow,
            3
        )

    )

)


print("\n" + "=" * 78)
print("What-if 탐색 범위")
print("=" * 78)


print(
    f"Fan RPM       : "
    f"{fan_options.min()} "
    f"~ {fan_options.max()}"
)

print(
    f"Coolant Temp  : "
    f"{coolant_options.min():.2f} "
    f"~ {coolant_options.max():.2f} C"
)

print(
    f"Coolant Flow  : "
    f"{flow_options.min():.3f} "
    f"~ {flow_options.max():.3f} LPM"
)


# ============================================================
# 12. 전체 What-if 조합 생성
# ============================================================

combinations = list(

    itertools.product(

        fan_options,

        coolant_options,

        flow_options

    )

)


scenario_df = pd.DataFrame(

    combinations,

    columns=[

        "Fan_RPM",

        "Coolant_Inlet_Temp_C",

        "Coolant_Flow_LPM"

    ]

)


print(
    "\n생성 Scenario 수 =",
    len(
        scenario_df
    )
)


# ============================================================
# 13. 모든 Scenario에 현재 Lot 상태 복제
# ============================================================

scenario_features = pd.DataFrame(

    [

        base_row[
            features
        ].to_dict()

    ]

    * len(
        scenario_df
    ),

    columns=features

)


# 냉각 조건만 변경
scenario_features[
    "Fan_RPM"
] = scenario_df[
    "Fan_RPM"
].values


scenario_features[
    "Coolant_Inlet_Temp_C"
] = scenario_df[
    "Coolant_Inlet_Temp_C"
].values


scenario_features[
    "Coolant_Flow_LPM"
] = scenario_df[
    "Coolant_Flow_LPM"
].values


# ============================================================
# 14. 모든 Scenario 미래온도 AI 예측
# ============================================================

scenario_df[
    "Predicted_Future_Max_Temp_C"
] = model.predict(

    scenario_features

)


# ============================================================
# 15. Cooling Power 계산
# ============================================================

scenario_df[
    "Cooling_Power_W"
] = calculate_cooling_power(

    scenario_df[
        "Fan_RPM"
    ],

    scenario_df[
        "Coolant_Inlet_Temp_C"
    ],

    scenario_df[
        "Coolant_Flow_LPM"
    ]

)


# ============================================================
# 16. Cooling Energy Index 계산
# ============================================================

scenario_df[
    "Cooling_Energy_Index"
] = cooling_energy_index(

    scenario_df[
        "Cooling_Power_W"
    ]

)


# ============================================================
# 17. Thermal Risk 계산
# ============================================================

scenario_df[
    "Thermal_Risk_Score"
] = thermal_risk_score(

    scenario_df[
        "Predicted_Future_Max_Temp_C"
    ]

)


# ============================================================
# 18. 기본 목적함수
#
# 70% = Thermal Risk
# 30% = Cooling Energy
# ============================================================

scenario_df[
    "Objective_Score"
] = (

    THERMAL_WEIGHT

    * scenario_df[
        "Thermal_Risk_Score"
    ]

    +

    ENERGY_WEIGHT

    * scenario_df[
        "Cooling_Energy_Index"
    ]

)


# ============================================================
# 19. 온도 Constraint
# ============================================================

scenario_df[
    "Safe_Temp"
] = (

    scenario_df[
        "Predicted_Future_Max_Temp_C"
    ]

    <= SAFE_TEMP_C

)


# ============================================================
# 20. 안전기준 초과 Penalty
# ============================================================

scenario_df[
    "Safety_Penalty"
] = np.maximum(

    scenario_df[
        "Predicted_Future_Max_Temp_C"
    ]

    - SAFE_TEMP_C,

    0

) * 10


scenario_df[
    "Penalized_Objective"
] = (

    scenario_df[
        "Objective_Score"
    ]

    +

    scenario_df[
        "Safety_Penalty"
    ]

)


# ============================================================
# 21. 최적조건 선정
#
# 안전조건이 하나라도 존재:
#    95℃ 이하 Scenario만 대상으로
#    Objective 최소값 선택
#
# 안전조건이 전혀 없다면:
#    Safety Penalty 포함 최소값 선택
# ============================================================

safe_scenarios = scenario_df[

    scenario_df[
        "Safe_Temp"
    ]

].copy()


if len(
    safe_scenarios
) > 0:

    best_index = safe_scenarios[
        "Objective_Score"
    ].idxmin()


    optimization_status = (

        "SAFE constraint satisfied"

    )


else:

    best_index = scenario_df[
        "Penalized_Objective"
    ].idxmin()


    optimization_status = (

        "No scenario reached safety threshold; "
        "best achievable condition selected"

    )


best = scenario_df.loc[
    best_index
].copy()


# ============================================================
# 22. 결과 계산
# ============================================================

temperature_reduction = (

    current_predicted_temp

    - best[
        "Predicted_Future_Max_Temp_C"
    ]

)


cooling_power_change = (

    best[
        "Cooling_Power_W"
    ]

    - current_cooling_power

)


energy_index_change = (

    best[
        "Cooling_Energy_Index"
    ]

    - current_energy_index

)


risk_reduction = (

    current_thermal_risk

    - best[
        "Thermal_Risk_Score"
    ]

)


# ============================================================
# 23. 결과 출력
# ============================================================

print("\n" + "=" * 78)
print("WHAT-IF OPTIMIZATION RESULT")
print("=" * 78)


print(
    "\nStatus:"
)

print(
    optimization_status
)


print("\n[CURRENT]")

print(
    f"Fan RPM        : "
    f"{current_fan:.0f}"
)

print(
    f"Coolant Temp   : "
    f"{current_coolant:.2f} C"
)

print(
    f"Coolant Flow   : "
    f"{current_flow:.3f} LPM"
)

print(
    f"Future Temp    : "
    f"{current_predicted_temp:.3f} C"
)

print(
    f"Cooling Power  : "
    f"{current_cooling_power:.2f} W"
)

print(
    f"Thermal Risk   : "
    f"{current_thermal_risk:.2f}"
)

print(
    f"Energy Index   : "
    f"{current_energy_index:.2f}"
)

print(
    f"Objective      : "
    f"{current_objective:.2f}"
)


print("\n[OPTIMIZED]")

print(
    f"Fan RPM        : "
    f"{best['Fan_RPM']:.0f}"
)

print(
    f"Coolant Temp   : "
    f"{best['Coolant_Inlet_Temp_C']:.2f} C"
)

print(
    f"Coolant Flow   : "
    f"{best['Coolant_Flow_LPM']:.3f} LPM"
)

print(
    f"Future Temp    : "
    f"{best['Predicted_Future_Max_Temp_C']:.3f} C"
)

print(
    f"Cooling Power  : "
    f"{best['Cooling_Power_W']:.2f} W"
)

print(
    f"Thermal Risk   : "
    f"{best['Thermal_Risk_Score']:.2f}"
)

print(
    f"Energy Index   : "
    f"{best['Cooling_Energy_Index']:.2f}"
)

print(
    f"Objective      : "
    f"{best['Objective_Score']:.2f}"
)


print("\n[IMPROVEMENT]")

print(
    f"Temperature Reduction = "
    f"{temperature_reduction:.3f} C"
)

print(
    f"Thermal Risk Reduction = "
    f"{risk_reduction:.2f}"
)

print(
    f"Cooling Power Change   = "
    f"{cooling_power_change:+.2f} W"
)

print(
    f"Energy Index Change    = "
    f"{energy_index_change:+.2f}"
)


# ============================================================
# 24. 선택 Lot 저장
# ============================================================

selected_columns = [

    "Lot_ID",

    "Wafer_ID",

    "HBM_Stack_Hi",

    "GPU_Power_W",

    "HBM_Temp_C",

    "GPU_Temp_C",

    "CPO_Temp_C",

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM",

    "AI_Predicted_Future_Max_Temp_C",

    "Hotspot_Zone",

    "Thermal_Risk_Level"

]


selected_columns = [

    col

    for col in selected_columns

    if col in df.columns

]


df.loc[
    [
        selected_index
    ],

    selected_columns

].to_csv(

    os.path.join(

        RESULT_DIR,

        "24_Selected_WhatIf_Lot.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 25. 전체 Scenario 저장
# ============================================================

scenario_df = scenario_df.sort_values(

    "Penalized_Objective",

    ascending=True

)


scenario_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "25_All_WhatIf_Scenarios.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 26. TOP 20 Scenario 저장
# ============================================================

if len(
    safe_scenarios
) > 0:

    top20 = safe_scenarios.sort_values(

        "Objective_Score",

        ascending=True

    ).head(
        20
    )


else:

    top20 = scenario_df.sort_values(

        "Penalized_Objective",

        ascending=True

    ).head(
        20
    )


top20.to_csv(

    os.path.join(

        RESULT_DIR,

        "26_Best_WhatIf_TOP20.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 27. Current vs Optimized Summary
# ============================================================

summary_df = pd.DataFrame(

    {

        "Condition": [

            "CURRENT",

            "OPTIMIZED"

        ],

        "Fan_RPM": [

            current_fan,

            best[
                "Fan_RPM"
            ]

        ],

        "Coolant_Inlet_Temp_C": [

            current_coolant,

            best[
                "Coolant_Inlet_Temp_C"
            ]

        ],

        "Coolant_Flow_LPM": [

            current_flow,

            best[
                "Coolant_Flow_LPM"
            ]

        ],

        "Predicted_Future_Max_Temp_C": [

            current_predicted_temp,

            best[
                "Predicted_Future_Max_Temp_C"
            ]

        ],

        "Cooling_Power_W": [

            current_cooling_power,

            best[
                "Cooling_Power_W"
            ]

        ],

        "Thermal_Risk_Score": [

            current_thermal_risk,

            best[
                "Thermal_Risk_Score"
            ]

        ],

        "Cooling_Energy_Index": [

            current_energy_index,

            best[
                "Cooling_Energy_Index"
            ]

        ],

        "Objective_Score": [

            current_objective,

            best[
                "Objective_Score"
            ]

        ]

    }

)


summary_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "27_Current_vs_Optimized.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 28. Temperature vs Cooling Energy Trade-off
# ============================================================

plt.figure(
    figsize=(9, 7)
)


plt.scatter(

    scenario_df[
        "Cooling_Energy_Index"
    ],

    scenario_df[
        "Predicted_Future_Max_Temp_C"
    ],

    alpha=0.35,

    label="What-if Scenarios"

)


plt.scatter(

    current_energy_index,

    current_predicted_temp,

    marker="x",

    s=130,

    label="Current"

)


plt.scatter(

    best[
        "Cooling_Energy_Index"
    ],

    best[
        "Predicted_Future_Max_Temp_C"
    ],

    marker="*",

    s=180,

    label="Optimized"

)


plt.axhline(

    SAFE_TEMP_C,

    linestyle="--",

    label=(
        f"PoC Safety Threshold "
        f"({SAFE_TEMP_C:.0f} C)"
    )

)


plt.xlabel(
    "Cooling Energy Index"
)


plt.ylabel(
    "Predicted Future Max Temperature (C)"
)


plt.title(
    "Thermal Performance vs Cooling Energy"
)


plt.legend()


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "28_Temperature_vs_Cooling_Energy.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 29. Current vs Optimized 온도 그래프
# ============================================================

conditions = [

    "Current",

    "Optimized"

]


temperatures = [

    current_predicted_temp,

    best[
        "Predicted_Future_Max_Temp_C"
    ]

]


plt.figure(
    figsize=(7, 6)
)


plt.bar(

    conditions,

    temperatures

)


plt.ylabel(
    "Future Package Max Temperature (C)"
)


plt.title(
    "Current vs Optimized Future Temperature"
)


for i, value in enumerate(
    temperatures
):

    plt.text(

        i,

        value + 0.2,

        f"{value:.2f} C",

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "29_Current_vs_Optimized_Temperature.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 30. Current vs Optimized Energy 그래프
# ============================================================

energy_values = [

    current_energy_index,

    best[
        "Cooling_Energy_Index"
    ]

]


plt.figure(
    figsize=(7, 6)
)


plt.bar(

    conditions,

    energy_values

)


plt.ylabel(
    "Cooling Energy Index"
)


plt.title(
    "Current vs Optimized Cooling Energy"
)


for i, value in enumerate(
    energy_values
):

    plt.text(

        i,

        value + 0.5,

        f"{value:.2f}",

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "30_Current_vs_Optimized_Energy.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 31. Fan × Flow Heatmap
#
# 최적 Coolant Temperature 고정
# ============================================================

best_coolant_temp = best[
    "Coolant_Inlet_Temp_C"
]


heatmap_data = scenario_df[

    np.isclose(

        scenario_df[
            "Coolant_Inlet_Temp_C"
        ],

        best_coolant_temp

    )

].copy()


pivot = heatmap_data.pivot_table(

    index="Coolant_Flow_LPM",

    columns="Fan_RPM",

    values="Predicted_Future_Max_Temp_C",

    aggfunc="mean"

)


plt.figure(
    figsize=(11, 7)
)


image = plt.imshow(

    pivot.values,

    aspect="auto",

    origin="lower"

)


plt.colorbar(

    image,

    label=(
        "Predicted Future Max Temp (C)"
    )

)


plt.xticks(

    range(
        len(
            pivot.columns
        )
    ),

    [
        str(
            int(
                value
            )
        )

        for value in pivot.columns

    ],

    rotation=45

)


plt.yticks(

    range(
        len(
            pivot.index
        )
    ),

    [

        f"{value:.2f}"

        for value in pivot.index

    ]

)


plt.xlabel(
    "Fan RPM"
)


plt.ylabel(
    "Coolant Flow (LPM)"
)


plt.title(

    "Fan RPM x Coolant Flow What-if Map\n"

    f"Coolant Temperature = "
    f"{best_coolant_temp:.2f} C"

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "31_Fan_Flow_WhatIf_Heatmap.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 32. 완료
# ============================================================

print("\n" + "=" * 78)
print("06 What-if Simulation & Optimization 완료")
print("=" * 78)


print(
    f"\n총 가상 실험 횟수 = "
    f"{len(scenario_df):,}"
)


print(
    f"안전조건({SAFE_TEMP_C:.0f} C 이하) "
    f"충족 Scenario = "
    f"{scenario_df['Safe_Temp'].sum():,}"
)


print(
    "\nresults 폴더:"
)


print(
    "24_Selected_WhatIf_Lot.csv"
)

print(
    "25_All_WhatIf_Scenarios.csv"
)

print(
    "26_Best_WhatIf_TOP20.csv"
)

print(
    "27_Current_vs_Optimized.csv"
)

print(
    "28_Temperature_vs_Cooling_Energy.png"
)

print(
    "29_Current_vs_Optimized_Temperature.png"
)

print(
    "30_Current_vs_Optimized_Energy.png"
)

print(
    "31_Fan_Flow_WhatIf_Heatmap.png"
)


print(
    "\n주의:"
)

print(

    "본 What-if 결과와 95 C 기준은 "
    "교육용 Digital Twin PoC 설정입니다."

)

print(

    "실제 장비 제어값 또는 실제 제품 "
    "안전 Spec으로 해석하면 안 됩니다."

)