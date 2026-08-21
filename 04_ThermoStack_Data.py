import os
import numpy as np
import pandas as pd

# 이전에 발생했던 Tkinter / GUI 경고 방지
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. 기본 설정
# ============================================================

SEED = 42
rng = np.random.default_rng(SEED)

INPUT_FILE = "HBM_CPO_data.csv"
OUTPUT_FILE = "ThermoStack_expanded_1000.csv"

RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)


print("=" * 72)
print("ThermoStack - 04 Synthetic Thermal PoC Data Extension")
print("=" * 72)


# ============================================================
# 1. 원본 데이터 불러오기
# ============================================================

df = pd.read_csv(INPUT_FILE)

original_columns = df.columns.tolist()


print(
    f"\n원본 데이터: "
    f"{df.shape[0]} rows x "
    f"{df.shape[1]} columns"
)


# ============================================================
# 2. 필수 컬럼 확인
# ============================================================

required_columns = [

    "Lot_ID",
    "Wafer_ID",

    "HBM_Stack_Hi",

    "GPU_Power_W",
    "Laser_Power_W",

    "Ambient_Temp_C",

    "TSV_Resistance_Ohm",

    "HBM_Temp_C",
    "CPO_Temp_C",

    "Optical_Loss_dB",

    "HBM_Bandwidth_GBps",

    "Failure_Probability"

]


missing_columns = [

    col for col in required_columns

    if col not in df.columns

]


if missing_columns:

    raise ValueError(
        f"필수 컬럼이 없습니다: {missing_columns}"
    )


# ============================================================
# 3. Min-Max 정규화 함수
# ============================================================

def minmax(series):

    minimum = float(series.min())
    maximum = float(series.max())

    if maximum == minimum:

        return pd.Series(
            np.zeros(len(series)),
            index=series.index
        )

    return (
        series - minimum
    ) / (
        maximum - minimum
    )


# ============================================================
# 4. 기본 변수
# ============================================================

n = len(df)

gpu_power_normalized = minmax(
    df["GPU_Power_W"]
)

hbm_bandwidth_normalized = minmax(
    df["HBM_Bandwidth_GBps"]
)

laser_power_normalized = minmax(
    df["Laser_Power_W"]
)

ambient = df[
    "Ambient_Temp_C"
]


# ============================================================
# 5. Timestamp 생성
#
# 교육용 PoC에서 각 행을
# 하나의 Package 상태 Snapshot으로 사용
# ============================================================

df["Timestamp"] = pd.date_range(

    "2026-08-20 09:00:00",

    periods=n,

    freq="1min"

)


# ============================================================
# 6. GPU Utilization 생성
# ============================================================

df["GPU_Utilization_pct"] = np.clip(

    35

    + 62 * gpu_power_normalized

    + rng.normal(
        0,
        4.0,
        n
    ),

    25,

    100

).round(2)


# ============================================================
# 7. HBM Load 생성
# ============================================================

df["HBM_Load_pct"] = np.clip(

    32

    + 65 * hbm_bandwidth_normalized

    + rng.normal(
        0,
        4.5,
        n
    ),

    20,

    100

).round(2)


# ============================================================
# 8. CPO Traffic 생성
# ============================================================

df["CPO_Traffic_pct"] = np.clip(

    30

    + 45 * hbm_bandwidth_normalized

    + 18 * laser_power_normalized

    + rng.normal(
        0,
        5.0,
        n
    ),

    15,

    100

).round(2)


# ============================================================
# 9. Fan RPM 생성
# ============================================================

df["Fan_RPM"] = np.clip(

    3000

    + 16 * (
        df["GPU_Utilization_pct"] - 50
    )

    + 28 * (
        ambient - 24.5
    )

    + rng.normal(
        0,
        280,
        n
    ),

    2200,

    6200

).round(0).astype(int)


# ============================================================
# 10. 냉각수 입구온도
# ============================================================

df["Coolant_Inlet_Temp_C"] = np.clip(

    21.5

    + 0.28 * (
        ambient - 24.5
    )

    + rng.normal(
        0,
        1.25,
        n
    ),

    17.0,

    27.0

).round(2)


# ============================================================
# 11. 냉각수 유량
# ============================================================

df["Coolant_Flow_LPM"] = np.clip(

    1.15

    + 0.010 * (
        df["GPU_Utilization_pct"] - 50
    )

    + 0.006 * (
        df["HBM_Load_pct"] - 50
    )

    + rng.normal(
        0,
        0.16,
        n
    ),

    0.8,

    2.4

).round(3)


# ============================================================
# 12. Cooling Power 계산
#
# Fan이 빨라질수록
# Flow가 증가할수록
# 냉각수 온도가 낮아질수록
#
# 냉각에너지 사용량 증가
# ============================================================

fan_normalized = (

    df["Fan_RPM"] - 2200

) / (

    6200 - 2200

)


flow_normalized = (

    df["Coolant_Flow_LPM"] - 0.8

) / (

    2.4 - 0.8

)


chiller_normalized = np.clip(

    (
        24
        - df["Coolant_Inlet_Temp_C"]
    )

    / (
        24 - 17
    ),

    0,

    1

)


df["Cooling_Power_W"] = (

    45

    + 185 * fan_normalized ** 3

    + 125 * flow_normalized ** 2

    + 90 * chiller_normalized ** 2

).round(2)


# ============================================================
# 13. 현재 GPU Temperature 생성
# ============================================================

df["GPU_Temp_C"] = np.clip(

    66

    + 0.055 * (
        df["GPU_Power_W"] - 500
    )

    + 0.055 * (
        df["GPU_Utilization_pct"] - 60
    )

    + 0.38 * (
        ambient - 25
    )

    - 0.00055 * (
        df["Fan_RPM"] - 3500
    )

    - 1.20 * (
        df["Coolant_Flow_LPM"] - 1.4
    )

    + 0.20 * (
        df["Coolant_Inlet_Temp_C"] - 22
    )

    + rng.normal(
        0,
        1.6,
        n
    ),

    55,

    110

).round(2)


# ============================================================
# 14. 현재 Package 최고온도
# ============================================================

df[
    "Current_Package_Max_Temp_C"
] = df[

    [
        "HBM_Temp_C",
        "GPU_Temp_C",
        "CPO_Temp_C"
    ]

].max(
    axis=1
).round(2)


# ============================================================
# 15. 냉각 효과 계산
#
# Fan ↑       → 온도 ↓
# Flow ↑      → 온도 ↓
# Coolant ↑   → 온도 ↑
# ============================================================

cooling_effect = (

    -0.00075 * (
        df["Fan_RPM"] - 3500
    )

    -1.45 * (
        df["Coolant_Flow_LPM"] - 1.4
    )

    +0.20 * (
        df["Coolant_Inlet_Temp_C"] - 22
    )

)


# ============================================================
# 16. 10분 후 HBM Temperature
# ============================================================

df[
    "Future_HBM_Temp_10min_C"
] = (

    df["HBM_Temp_C"]

    + 0.030 * (
        df["HBM_Load_pct"] - 60
    )

    + 0.018 * (
        df["GPU_Utilization_pct"] - 60
    )

    + 0.20 * (
        (
            df["HBM_Stack_Hi"] - 8
        )
        / 4
    )

    + 0.10 * (
        ambient - 25
    )

    + cooling_effect

    + rng.normal(
        0,
        0.90,
        n
    )

).round(2)


# ============================================================
# 17. 10분 후 GPU Temperature
# ============================================================

df[
    "Future_GPU_Temp_10min_C"
] = (

    df["GPU_Temp_C"]

    + 0.040 * (
        df["GPU_Utilization_pct"] - 60
    )

    + 0.012 * (
        df["HBM_Load_pct"] - 60
    )

    + 0.12 * (
        ambient - 25
    )

    + 1.05 * cooling_effect

    + rng.normal(
        0,
        1.00,
        n
    )

).round(2)


# ============================================================
# 18. 10분 후 CPO Temperature
# ============================================================

df[
    "Future_CPO_Temp_10min_C"
] = (

    df["CPO_Temp_C"]

    + 0.027 * (
        df["CPO_Traffic_pct"] - 60
    )

    + 0.12 * (
        df["Laser_Power_W"] - 7.8
    )

    + 0.08 * (
        ambient - 25
    )

    + 0.75 * cooling_effect

    + rng.normal(
        0,
        0.75,
        n
    )

).round(2)


# ============================================================
# 19. Future Package 최고온도
#
# ★ 이후 AI 모델의 메인 Target
# ============================================================

future_temperature_columns = [

    "Future_HBM_Temp_10min_C",

    "Future_GPU_Temp_10min_C",

    "Future_CPO_Temp_10min_C"

]


df[
    "Future_Package_Max_Temp_10min_C"
] = df[

    future_temperature_columns

].max(
    axis=1
).round(2)


# ============================================================
# 20. Thermal Imbalance
# ============================================================

df[
    "Thermal_Imbalance_C"
] = (

    df[
        future_temperature_columns
    ].max(axis=1)

    -

    df[
        future_temperature_columns
    ].min(axis=1)

).round(2)


# ============================================================
# 21. Hotspot Zone
#
# 각 부품별 절대온도가 아니라
# 각 부품의 Thermal Stress 기준으로 비교
# ============================================================

thermal_stress = np.column_stack(

    [

        (
            df["Future_HBM_Temp_10min_C"]
            - 85
        ) / 15,

        (
            df["Future_GPU_Temp_10min_C"]
            - 75
        ) / 15,

        (
            df["Future_CPO_Temp_10min_C"]
            - 60
        ) / 12

    ]

)


zones = np.array(

    [
        "HBM",
        "GPU",
        "CPO"
    ]

)


df[
    "Hotspot_Zone"
] = zones[

    thermal_stress.argmax(
        axis=1
    )

]


# ============================================================
# 22. Thermal Risk Index
# ============================================================

temperature_risk = np.clip(

    (
        df[
            "Future_Package_Max_Temp_10min_C"
        ]

        - 75

    ) / 30,

    0,

    1

)


imbalance_risk = np.clip(

    df[
        "Thermal_Imbalance_C"
    ] / 35,

    0,

    1

)


failure_risk = np.clip(

    df[
        "Failure_Probability"
    ],

    0,

    1

)


optical_risk = np.clip(

    (
        df[
            "Optical_Loss_dB"
        ]

        - 1.0

    ) / 1.5,

    0,

    1

)


df[
    "Thermal_Risk_Index"
] = (

    100 * (

        0.55 * temperature_risk

        + 0.15 * imbalance_risk

        + 0.20 * failure_risk

        + 0.10 * optical_risk

    )

).clip(
    0,
    100
).round(2)


# ============================================================
# 23. Risk Level
# ============================================================

df[
    "Thermal_Risk_Level"
] = pd.cut(

    df[
        "Thermal_Risk_Index"
    ],

    bins=[

        -np.inf,

        35,

        60,

        np.inf

    ],

    labels=[

        "NORMAL",

        "WARNING",

        "CRITICAL"

    ]

).astype(str)


# ============================================================
# 24. Cooling Energy Index
# ============================================================

cooling_min = df[
    "Cooling_Power_W"
].min()

cooling_max = df[
    "Cooling_Power_W"
].max()


df[
    "Cooling_Energy_Index"
] = (

    100

    * (

        df[
            "Cooling_Power_W"
        ]

        - cooling_min

    )

    / (

        cooling_max
        - cooling_min

    )

).round(2)


# ============================================================
# 25. Thermal + Quality 종합 위험도
# ============================================================

df[
    "Thermal_Quality_Risk"
] = (

    0.70
    * df[
        "Thermal_Risk_Index"
    ]

    +

    30
    * df[
        "Failure_Probability"
    ]

).clip(
    0,
    100
).round(2)


# ============================================================
# 26. 데이터 출처 표시
#
# 발표할 때 합성 데이터임을 명확히 표시하기 위함
# ============================================================

df[
    "Synthetic_Extension_Flag"
] = 1


df[
    "Data_Provenance"
] = (

    "Original_23cols + Synthetic_Thermal_PoC"

)


# ============================================================
# 27. 원본 컬럼 보존 확인
# ============================================================

assert all(

    column in df.columns

    for column in original_columns

)


assert len(
    original_columns
) == 23


# ============================================================
# 28. 확장 CSV 저장
# ============================================================

df.to_csv(

    OUTPUT_FILE,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 29. Summary 저장
# ============================================================

summary_columns = [

    "GPU_Utilization_pct",

    "HBM_Load_pct",

    "CPO_Traffic_pct",

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM",

    "Cooling_Power_W",

    "GPU_Temp_C",

    "Current_Package_Max_Temp_C",

    "Future_HBM_Temp_10min_C",

    "Future_GPU_Temp_10min_C",

    "Future_CPO_Temp_10min_C",

    "Future_Package_Max_Temp_10min_C",

    "Thermal_Imbalance_C",

    "Thermal_Risk_Index",

    "Cooling_Energy_Index",

    "Thermal_Quality_Risk"

]


summary = df[

    summary_columns

].describe().T


summary.to_csv(

    os.path.join(

        RESULT_DIR,

        "13_Extended_Data_Summary.csv"

    ),

    encoding="utf-8-sig"

)


# ============================================================
# 30. 현재 vs 10분 후 온도 검증 그래프
# ============================================================

plt.figure(
    figsize=(8, 7)
)


plt.scatter(

    df[
        "Current_Package_Max_Temp_C"
    ],

    df[
        "Future_Package_Max_Temp_10min_C"
    ],

    alpha=0.45

)


minimum = min(

    df[
        "Current_Package_Max_Temp_C"
    ].min(),

    df[
        "Future_Package_Max_Temp_10min_C"
    ].min()

)


maximum = max(

    df[
        "Current_Package_Max_Temp_C"
    ].max(),

    df[
        "Future_Package_Max_Temp_10min_C"
    ].max()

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

    "Current Package Max Temperature (C)"

)


plt.ylabel(

    "Future Package Max Temperature - 10 min (C)"

)


plt.title(

    "Current vs Future Package Maximum Temperature"

)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "13_Current_vs_Future_Temperature.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 31. Risk Level 그래프
# ============================================================

risk_counts = (

    df[
        "Thermal_Risk_Level"
    ]

    .value_counts()

    .reindex(

        [
            "NORMAL",
            "WARNING",
            "CRITICAL"
        ],

        fill_value=0

    )

)


plt.figure(
    figsize=(8, 6)
)


plt.bar(

    risk_counts.index,

    risk_counts.values

)


plt.ylabel(
    "Count"
)


plt.title(

    "Thermal Risk Level Distribution"

)


for i, value in enumerate(

    risk_counts.values

):

    plt.text(

        i,

        value + 5,

        str(value),

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "14_Thermal_Risk_Distribution.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 32. Hotspot Zone 그래프
# ============================================================

hotspot_counts = (

    df[
        "Hotspot_Zone"
    ]

    .value_counts()

    .reindex(

        [
            "HBM",
            "GPU",
            "CPO"
        ],

        fill_value=0

    )

)


plt.figure(
    figsize=(8, 6)
)


plt.bar(

    hotspot_counts.index,

    hotspot_counts.values

)


plt.ylabel(
    "Count"
)


plt.title(

    "Predicted Hotspot Zone Distribution"

)


for i, value in enumerate(

    hotspot_counts.values

):

    plt.text(

        i,

        value + 5,

        str(value),

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(

        RESULT_DIR,

        "15_Hotspot_Zone_Distribution.png"

    ),

    dpi=300

)


plt.close()


# ============================================================
# 33. 결과 출력
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "확장 데이터 생성 완료"
)

print(
    "=" * 72
)


print(
    f"\n저장 파일: {OUTPUT_FILE}"
)


print(

    f"최종 데이터 크기: "
    f"{df.shape[0]} rows x "
    f"{df.shape[1]} columns"

)


print(

    f"원본 컬럼: "
    f"{len(original_columns)}개 "
    f"(삭제 없음)"

)


print(

    f"추가 컬럼: "
    f"{df.shape[1] - len(original_columns)}개"

)


print(
    "\n[주요 범위]"
)


check_columns = [

    "Fan_RPM",

    "Coolant_Inlet_Temp_C",

    "Coolant_Flow_LPM",

    "GPU_Temp_C",

    "Current_Package_Max_Temp_C",

    "Future_Package_Max_Temp_10min_C",

    "Thermal_Risk_Index"

]


for column in check_columns:

    print(

        f"{column:36s}"

        f" min={df[column].min():8.2f}"

        f" mean={df[column].mean():8.2f}"

        f" max={df[column].max():8.2f}"

    )


print(
    "\n[Risk Level]"
)

print(

    df[
        "Thermal_Risk_Level"
    ].value_counts()

)


print(
    "\n[Hotspot Zone]"
)

print(

    df[
        "Hotspot_Zone"
    ].value_counts()

)


print(
    "\n생성된 검증 파일:"
)

print(
    "results/13_Extended_Data_Summary.csv"
)

print(
    "results/13_Current_vs_Future_Temperature.png"
)

print(
    "results/14_Thermal_Risk_Distribution.png"
)

print(
    "results/15_Hotspot_Zone_Distribution.png"
)


print(
    "\n주의:"
)

print(

    "추가 컬럼은 교육용 Digital Twin PoC를 위한 "
    "합성/파생 데이터입니다."

)

print(

    "실제 FAB 센서 측정값 또는 "
    "실증 성능으로 표현하면 안 됩니다."

)