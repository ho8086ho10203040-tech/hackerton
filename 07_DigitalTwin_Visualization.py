import os
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ============================================================
# 0. 기본 설정
# ============================================================

DATA_FILE = "ThermoStack_expanded_1000.csv"

SELECTED_FILE = (
    "results/24_Selected_WhatIf_Lot.csv"
)

OPTIMIZED_FILE = (
    "results/27_Current_vs_Optimized.csv"
)

TOP20_FILE = (
    "results/26_Best_WhatIf_TOP20.csv"
)

RESULT_DIR = "results"

SAFE_TEMP_C = 95.0

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


print("=" * 78)
print("ThermoStack - 07 Digital Twin Visualization")
print("=" * 78)


# ============================================================
# 1. 데이터 불러오기
# ============================================================

df = pd.read_csv(
    DATA_FILE
)

selected = pd.read_csv(
    SELECTED_FILE
)

optimization = pd.read_csv(
    OPTIMIZED_FILE
)

top20 = pd.read_csv(
    TOP20_FILE
)


# ============================================================
# 2. 선택 Lot 정보
# ============================================================

lot_id = selected.loc[
    0,
    "Lot_ID"
]

wafer_id = selected.loc[
    0,
    "Wafer_ID"
]


print("\nSelected Lot:")
print("Lot   =", lot_id)
print("Wafer =", wafer_id)


# ============================================================
# 3. 원본 확장 데이터에서 해당 Lot 검색
# ============================================================

lot_data = df[

    (
        df["Lot_ID"]
        == lot_id
    )

    &

    (
        df["Wafer_ID"]
        == wafer_id
    )

].copy()


if len(
    lot_data
) == 0:

    raise ValueError(
        "Selected Lot을 expanded 데이터에서 찾지 못했습니다."
    )


row = lot_data.iloc[
    0
]


# ============================================================
# 4. Current / Optimized 결과
# ============================================================

current_row = optimization[

    optimization[
        "Condition"
    ]

    == "CURRENT"

].iloc[
    0
]


optimized_row = optimization[

    optimization[
        "Condition"
    ]

    == "OPTIMIZED"

].iloc[
    0
]


current_future_temp = float(

    current_row[
        "Predicted_Future_Max_Temp_C"
    ]

)


optimized_future_temp = float(

    optimized_row[
        "Predicted_Future_Max_Temp_C"
    ]

)


temperature_reduction = (

    current_future_temp
    - optimized_future_temp

)


current_energy = float(

    current_row[
        "Cooling_Energy_Index"
    ]

)


optimized_energy = float(

    optimized_row[
        "Cooling_Energy_Index"
    ]

)


energy_change = (

    optimized_energy
    - current_energy

)


# ============================================================
# 5. 현재 Component Temperature
# ============================================================

current_component_temps = {

    "HBM":
        float(
            row[
                "HBM_Temp_C"
            ]
        ),

    "GPU":
        float(
            row[
                "GPU_Temp_C"
            ]
        ),

    "CPO":
        float(
            row[
                "CPO_Temp_C"
            ]
        )

}


# ============================================================
# 6. 10분 후 Baseline Component Temperature
#
# 이 값은 04에서 만든 Synthetic Thermal PoC 값
# ============================================================

future_component_temps = {

    "HBM":
        float(
            row[
                "Future_HBM_Temp_10min_C"
            ]
        ),

    "GPU":
        float(
            row[
                "Future_GPU_Temp_10min_C"
            ]
        ),

    "CPO":
        float(
            row[
                "Future_CPO_Temp_10min_C"
            ]
        )

}


hotspot_zone = str(

    row[
        "Hotspot_Zone"
    ]

)


thermal_risk_level = str(

    row[
        "Thermal_Risk_Level"
    ]

)


thermal_risk_index = float(

    row[
        "Thermal_Risk_Index"
    ]

)


# ============================================================
# 7. Current Thermal Map
# ============================================================

labels = [

    "HBM",

    "GPU",

    "CPO"

]


current_values = np.array(

    [

        current_component_temps[
            "HBM"
        ],

        current_component_temps[
            "GPU"
        ],

        current_component_temps[
            "CPO"
        ]

    ]

)


thermal_matrix = np.array(

    [
        current_values
    ]

)


plt.figure(
    figsize=(10, 4)
)


image = plt.imshow(

    thermal_matrix,

    aspect="auto"

)


plt.colorbar(

    image,

    label="Temperature (C)"

)


plt.xticks(

    range(
        len(
            labels
        )
    ),

    labels

)


plt.yticks(
    []
)


for i, value in enumerate(
    current_values
):

    plt.text(

        i,

        0,

        f"{value:.2f} C",

        ha="center",

        va="center",

        fontsize=13

    )


plt.title(

    f"Current Package Thermal Map\n"
    f"{lot_id} / {wafer_id}"

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "32_Current_Thermal_Map.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 8. Future Baseline Thermal Map
# ============================================================

future_values = np.array(

    [

        future_component_temps[
            "HBM"
        ],

        future_component_temps[
            "GPU"
        ],

        future_component_temps[
            "CPO"
        ]

    ]

)


thermal_matrix = np.array(

    [
        future_values
    ]

)


plt.figure(
    figsize=(10, 4)
)


image = plt.imshow(

    thermal_matrix,

    aspect="auto"

)


plt.colorbar(

    image,

    label="Temperature (C)"

)


plt.xticks(

    range(
        len(
            labels
        )
    ),

    labels

)


plt.yticks(
    []
)


for i, value in enumerate(
    future_values
):

    plt.text(

        i,

        0,

        f"{value:.2f} C",

        ha="center",

        va="center",

        fontsize=13

    )


plt.title(

    "Predicted Component Thermal Map - 10 min\n"

    f"Hotspot Zone = {hotspot_zone}"

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "33_Future_Thermal_Map.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 9. Package Layout Thermal Map
#
# 간단한 HBM - GPU - CPO 패키지 구조
# ============================================================

fig, ax = plt.subplots(

    figsize=(11, 7)

)


ax.set_xlim(
    0,
    10
)

ax.set_ylim(
    0,
    7
)

ax.axis(
    "off"
)


# ------------------------------------------------------------
# HBM
# ------------------------------------------------------------

hbm_rect = Rectangle(

    (
        1.0,
        2.5
    ),

    2.2,

    2.0,

    fill=False,

    linewidth=3

)


ax.add_patch(
    hbm_rect
)


ax.text(

    2.1,

    3.75,

    "HBM",

    ha="center",

    va="center",

    fontsize=16,

    weight="bold"

)


ax.text(

    2.1,

    3.15,

    f"{future_component_temps['HBM']:.2f} C",

    ha="center",

    va="center",

    fontsize=13

)


# ------------------------------------------------------------
# GPU
# ------------------------------------------------------------

gpu_rect = Rectangle(

    (
        4.0,
        2.2
    ),

    2.4,

    2.6,

    fill=False,

    linewidth=3

)


ax.add_patch(
    gpu_rect
)


ax.text(

    5.2,

    3.75,

    "GPU",

    ha="center",

    va="center",

    fontsize=16,

    weight="bold"

)


ax.text(

    5.2,

    3.15,

    f"{future_component_temps['GPU']:.2f} C",

    ha="center",

    va="center",

    fontsize=13

)


# ------------------------------------------------------------
# CPO
# ------------------------------------------------------------

cpo_rect = Rectangle(

    (
        7.2,
        2.5
    ),

    2.0,

    2.0,

    fill=False,

    linewidth=3

)


ax.add_patch(
    cpo_rect
)


ax.text(

    8.2,

    3.75,

    "CPO",

    ha="center",

    va="center",

    fontsize=16,

    weight="bold"

)


ax.text(

    8.2,

    3.15,

    f"{future_component_temps['CPO']:.2f} C",

    ha="center",

    va="center",

    fontsize=13

)


# ------------------------------------------------------------
# Hotspot 표시
# ------------------------------------------------------------

hotspot_x = {

    "HBM":
        2.1,

    "GPU":
        5.2,

    "CPO":
        8.2

}.get(

    hotspot_zone,

    5.2

)


ax.text(

    hotspot_x,

    5.35,

    "HOTSPOT",

    ha="center",

    fontsize=15,

    weight="bold"

)


ax.annotate(

    "",

    xy=(

        hotspot_x,

        4.75

    ),

    xytext=(

        hotspot_x,

        5.15

    ),

    arrowprops={

        "arrowstyle":
            "->",

        "linewidth":
            2

    }

)


ax.text(

    5.0,

    6.35,

    "ThermoStack Digital Twin - Future Thermal State",

    ha="center",

    fontsize=18,

    weight="bold"

)


ax.text(

    5.0,

    0.85,

    (
        f"Lot: {lot_id}   |   "
        f"Risk Index: {thermal_risk_index:.1f}   |   "
        f"Risk Level: {thermal_risk_level}"
    ),

    ha="center",

    fontsize=12

)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "34_Digital_Twin_Package_Map.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 10. Digital Twin Dashboard
# ============================================================

fig = plt.figure(

    figsize=(14, 9)

)


fig.suptitle(

    "ThermoStack Twin - AI Thermal Digital Twin",

    fontsize=22,

    weight="bold"

)


# ============================================================
# LEFT TOP
# 미래 온도
# ============================================================

ax1 = fig.add_axes(

    [
        0.06,
        0.57,
        0.40,
        0.28
    ]

)


ax1.bar(

    [
        "Current\nCondition",

        "Optimized\nCondition"

    ],

    [

        current_future_temp,

        optimized_future_temp

    ]

)


ax1.axhline(

    SAFE_TEMP_C,

    linestyle="--",

    label="PoC Threshold 95 C"

)


ax1.set_ylabel(
    "Future Max Temp (C)"
)


ax1.set_title(
    "10-min Future Temperature"
)


ax1.legend()


for i, value in enumerate(

    [

        current_future_temp,

        optimized_future_temp

    ]

):

    ax1.text(

        i,

        value + 0.3,

        f"{value:.2f} C",

        ha="center",

        fontsize=11

    )


# ============================================================
# RIGHT TOP
# 냉각 에너지
# ============================================================

ax2 = fig.add_axes(

    [
        0.55,
        0.57,
        0.39,
        0.28
    ]

)


ax2.bar(

    [
        "Current",

        "Optimized"

    ],

    [

        current_energy,

        optimized_energy

    ]

)


ax2.set_ylabel(
    "Cooling Energy Index"
)


ax2.set_title(
    "Cooling Energy Trade-off"
)


for i, value in enumerate(

    [

        current_energy,

        optimized_energy

    ]

):

    ax2.text(

        i,

        value + 0.5,

        f"{value:.1f}",

        ha="center"

    )


# ============================================================
# LEFT BOTTOM
# 추천 냉각 조건
# ============================================================

ax3 = fig.add_axes(

    [
        0.06,
        0.10,
        0.40,
        0.35
    ]

)


ax3.axis(
    "off"
)


recommendation_text = (

    "RECOMMENDED COOLING CONDITION\n\n"

    f"Fan RPM\n"
    f"{optimized_row['Fan_RPM']:.0f} RPM\n\n"

    f"Coolant Inlet Temperature\n"
    f"{optimized_row['Coolant_Inlet_Temp_C']:.2f} C\n\n"

    f"Coolant Flow\n"
    f"{optimized_row['Coolant_Flow_LPM']:.3f} LPM\n\n"

    f"Expected Temperature Reduction\n"
    f"{temperature_reduction:.2f} C"

)


ax3.text(

    0.05,

    0.95,

    recommendation_text,

    va="top",

    fontsize=14,

    linespacing=1.5

)


# ============================================================
# RIGHT BOTTOM
# 상태 요약
# ============================================================

ax4 = fig.add_axes(

    [
        0.55,
        0.10,
        0.39,
        0.35
    ]

)


ax4.axis(
    "off"
)


if optimized_future_temp <= SAFE_TEMP_C:

    constraint_status = (
        "SAFE THRESHOLD ACHIEVED"
    )

else:

    constraint_status = (
        "SAFE THRESHOLD NOT ACHIEVED"
    )


status_text = (

    "DIGITAL TWIN STATUS\n\n"

    f"Lot ID\n"
    f"{lot_id}\n\n"

    f"Predicted Hotspot\n"
    f"{hotspot_zone}\n\n"

    f"Thermal Risk Level\n"
    f"{thermal_risk_level}\n\n"

    f"Optimization Status\n"
    f"{constraint_status}\n\n"

    f"Energy Index Change\n"
    f"{energy_change:+.2f}"

)


ax4.text(

    0.05,

    0.95,

    status_text,

    va="top",

    fontsize=14,

    linespacing=1.45

)


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "35_ThermoStack_Digital_Twin_Dashboard.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 11. Optimization TOP 10 시각화
# ============================================================

top10 = top20.head(
    10
).copy()


top10 = top10.reset_index(
    drop=True
)


plt.figure(

    figsize=(11, 7)

)


plt.scatter(

    top10[
        "Cooling_Energy_Index"
    ],

    top10[
        "Predicted_Future_Max_Temp_C"
    ],

    s=100

)


for i, row_top in top10.iterrows():

    plt.text(

        row_top[
            "Cooling_Energy_Index"
        ],

        row_top[
            "Predicted_Future_Max_Temp_C"
        ],

        f"#{i+1}",

        fontsize=9

    )


plt.xlabel(
    "Cooling Energy Index"
)


plt.ylabel(
    "Future Max Temperature (C)"
)


plt.title(
    "TOP 10 Cooling Optimization Candidates"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "36_TOP10_Optimization_Candidates.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 12. Dashboard Summary JSON
# ============================================================

dashboard_summary = {

    "Lot_ID":
        str(
            lot_id
        ),

    "Wafer_ID":
        str(
            wafer_id
        ),

    "Hotspot_Zone":
        hotspot_zone,

    "Thermal_Risk_Level":
        thermal_risk_level,

    "Current_Predicted_Future_Temp_C":
        round(
            current_future_temp,
            3
        ),

    "Optimized_Predicted_Future_Temp_C":
        round(
            optimized_future_temp,
            3
        ),

    "Temperature_Reduction_C":
        round(
            temperature_reduction,
            3
        ),

    "Recommended_Fan_RPM":
        int(
            optimized_row[
                "Fan_RPM"
            ]
        ),

    "Recommended_Coolant_Temp_C":
        round(
            float(
                optimized_row[
                    "Coolant_Inlet_Temp_C"
                ]
            ),
            2
        ),

    "Recommended_Coolant_Flow_LPM":
        round(
            float(
                optimized_row[
                    "Coolant_Flow_LPM"
                ]
            ),
            3
        ),

    "Current_Cooling_Energy_Index":
        round(
            current_energy,
            2
        ),

    "Optimized_Cooling_Energy_Index":
        round(
            optimized_energy,
            2
        ),

    "Safety_Threshold_C":
        SAFE_TEMP_C,

    "Safety_Constraint_Met":
        bool(
            optimized_future_temp
            <= SAFE_TEMP_C
        ),

    "Data_Type":
        "Educational Synthetic Thermal PoC"

}


with open(

    os.path.join(

        RESULT_DIR,

        "37_Digital_Twin_Summary.json"

    ),

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        dashboard_summary,

        f,

        ensure_ascii=False,

        indent=4

    )


# ============================================================
# 13. 최종 Summary CSV
# ============================================================

summary_df = pd.DataFrame(

    [

        dashboard_summary

    ]

)


summary_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "37_Digital_Twin_Summary.csv"

    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 14. 결과 출력
# ============================================================

print("\n" + "=" * 78)
print("07 Digital Twin Visualization 완료")
print("=" * 78)


print("\nLot:")
print(
    lot_id
)


print("\nHotspot:")
print(
    hotspot_zone
)


print("\nFuture Temperature")

print(
    f"Current   = "
    f"{current_future_temp:.3f} C"
)

print(
    f"Optimized = "
    f"{optimized_future_temp:.3f} C"
)

print(
    f"Reduction = "
    f"{temperature_reduction:.3f} C"
)


print("\nRecommended Cooling")

print(
    f"Fan RPM       = "
    f"{optimized_row['Fan_RPM']:.0f}"
)

print(
    f"Coolant Temp  = "
    f"{optimized_row['Coolant_Inlet_Temp_C']:.2f} C"
)

print(
    f"Coolant Flow  = "
    f"{optimized_row['Coolant_Flow_LPM']:.3f} LPM"
)


print("\nSafety Constraint")

if optimized_future_temp <= SAFE_TEMP_C:

    print(
        "95 C 이하 달성"
    )

else:

    print(
        "95 C 이하 미달성"
    )

    print(
        "→ 현재 탐색 범위 내 Best Achievable Condition 사용"
    )


print("\n생성 파일:")

print(
    "32_Current_Thermal_Map.png"
)

print(
    "33_Future_Thermal_Map.png"
)

print(
    "34_Digital_Twin_Package_Map.png"
)

print(
    "35_ThermoStack_Digital_Twin_Dashboard.png"
)

print(
    "36_TOP10_Optimization_Candidates.png"
)

print(
    "37_Digital_Twin_Summary.json"
)

print(
    "37_Digital_Twin_Summary.csv"
)


print("\n주의:")

print(
    "07 화면은 교육용 합성 Thermal PoC 결과를 시각화한 것입니다."
)

print(
    "실제 제품의 온도 한계 또는 실제 장비 자동제어 화면이 아닙니다."
)