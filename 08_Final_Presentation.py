import os
import shutil
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. 기본 설정
# ============================================================

RESULT_DIR = "results"
PPT_DIR = "PPT_Assets"

os.makedirs(PPT_DIR, exist_ok=True)

print("=" * 75)
print("ThermoStack - 08 Final Presentation Package")
print("=" * 75)


# ============================================================
# 1. 최종 Digital Twin 결과 불러오기
# ============================================================

summary_file = os.path.join(
    RESULT_DIR,
    "37_Digital_Twin_Summary.csv"
)

summary = pd.read_csv(summary_file)

row = summary.iloc[0]


lot_id = row["Lot_ID"]
wafer_id = row["Wafer_ID"]

hotspot = row["Hotspot_Zone"]

current_temp = float(
    row["Current_Predicted_Future_Temp_C"]
)

optimized_temp = float(
    row["Optimized_Predicted_Future_Temp_C"]
)

temp_reduction = float(
    row["Temperature_Reduction_C"]
)

fan_rpm = int(
    row["Recommended_Fan_RPM"]
)

coolant_temp = float(
    row["Recommended_Coolant_Temp_C"]
)

coolant_flow = float(
    row["Recommended_Coolant_Flow_LPM"]
)

current_energy = float(
    row["Current_Cooling_Energy_Index"]
)

optimized_energy = float(
    row["Optimized_Cooling_Energy_Index"]
)

safety_met = bool(
    row["Safety_Constraint_Met"]
)


# ============================================================
# 2. AI 성능 결과
# ============================================================

performance = pd.read_csv(
    os.path.join(
        RESULT_DIR,
        "16_Temperature_Model_Performance.csv"
    )
)

best_model = performance.iloc[0]

model_name = best_model["Model"]
mae = float(best_model["MAE_C"])
rmse = float(best_model["RMSE_C"])
r2 = float(best_model["R2"])


# ============================================================
# 3. Failure Prediction 결과
# ============================================================

failure_performance = pd.read_csv(
    os.path.join(
        RESULT_DIR,
        "08_Model_Performance.csv"
    )
)

failure_best = (
    failure_performance
    .sort_values(
        "R2",
        ascending=False
    )
    .iloc[0]
)

failure_model = failure_best["Model"]
failure_r2 = float(
    failure_best["R2"]
)


# ============================================================
# 4. 발표용 핵심 그래프 복사
# ============================================================

ppt_files = [

    # 1차 논리 증명
    "01_HBM_Stack_vs_Temperature_Boxplot.png",
    "02_HBM_Stack_Average_Temperature.png",
    "03_HBM_Temp_vs_TSV_Resistance.png",
    "04_CPO_Temp_vs_Optical_Loss.png",
    "05_Warpage_vs_Yield.png",

    # AI
    "16_Temperature_Model_Error.png",
    "17_Temperature_Model_R2.png",
    "18_Temperature_Actual_vs_Predicted.png",
    "20_Temperature_Feature_Importance.png",

    # What-if
    "28_Temperature_vs_Cooling_Energy.png",
    "29_Current_vs_Optimized_Temperature.png",
    "31_Fan_Flow_WhatIf_Heatmap.png",

    # Digital Twin
    "34_Digital_Twin_Package_Map.png",
    "35_ThermoStack_Digital_Twin_Dashboard.png"

]


copied_files = []


for file_name in ppt_files:

    source = os.path.join(
        RESULT_DIR,
        file_name
    )

    destination = os.path.join(
        PPT_DIR,
        file_name
    )

    if os.path.exists(source):

        shutil.copy2(
            source,
            destination
        )

        copied_files.append(
            file_name
        )


# ============================================================
# 5. 발표 핵심 수치 CSV
# ============================================================

presentation_summary = pd.DataFrame({

    "Item": [

        "Selected Lot",
        "Wafer",
        "Predicted Hotspot",

        "Temperature AI Model",
        "Temperature AI MAE_C",
        "Temperature AI RMSE_C",
        "Temperature AI R2",

        "Failure AI Model",
        "Failure AI R2",

        "Current Future Max Temp_C",
        "Optimized Future Max Temp_C",
        "Temperature Reduction_C",

        "Recommended Fan_RPM",
        "Recommended Coolant Temp_C",
        "Recommended Coolant Flow_LPM",

        "Current Cooling Energy Index",
        "Optimized Cooling Energy Index",

        "95C Safety Constraint"

    ],

    "Value": [

        lot_id,
        wafer_id,
        hotspot,

        model_name,
        round(mae, 4),
        round(rmse, 4),
        round(r2, 4),

        failure_model,
        round(failure_r2, 4),

        round(current_temp, 3),
        round(optimized_temp, 3),
        round(temp_reduction, 3),

        fan_rpm,
        round(coolant_temp, 2),
        round(coolant_flow, 3),

        round(current_energy, 2),
        round(optimized_energy, 2),

        (
            "ACHIEVED"
            if safety_met
            else "NOT ACHIEVED - Best Achievable"
        )

    ]

})


presentation_summary.to_csv(

    os.path.join(
        PPT_DIR,
        "00_ThermoStack_Final_Summary.csv"
    ),

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 6. 최종 발표 한 장 Summary
# ============================================================

fig = plt.figure(
    figsize=(15, 9)
)

fig.suptitle(
    "ThermoStack Twin - Final PoC Summary",
    fontsize=23,
    weight="bold"
)


# ------------------------------------------------------------
# 문제 / 솔루션
# ------------------------------------------------------------

ax1 = fig.add_axes(
    [0.05, 0.60, 0.42, 0.27]
)

ax1.axis("off")

problem_text = (

    "PROBLEM\n\n"

    "HBM high stacking and AI accelerator power\n"
    "increase package thermal load and hotspot risk.\n\n"

    "SOLUTION\n\n"

    "1. Analyze HBM-CPO thermal relationships\n"
    "2. Predict 10-min future package temperature\n"
    "3. Run cooling What-if simulation\n"
    "4. Recommend optimized cooling condition"

)

ax1.text(
    0,
    1,
    problem_text,
    va="top",
    fontsize=14,
    linespacing=1.45
)


# ------------------------------------------------------------
# AI 성능
# ------------------------------------------------------------

ax2 = fig.add_axes(
    [0.53, 0.60, 0.42, 0.27]
)

ax2.axis("off")

ai_text = (

    "AI TEMPERATURE PREDICTION\n\n"

    f"Best Model : {model_name}\n\n"

    f"MAE  : {mae:.3f} C\n"
    f"RMSE : {rmse:.3f} C\n"
    f"R2   : {r2:.4f}\n\n"

    "Target\n"
    "Future Package Max Temperature - 10 min"

)

ax2.text(
    0,
    1,
    ai_text,
    va="top",
    fontsize=15,
    linespacing=1.5
)


# ------------------------------------------------------------
# Current vs Optimized
# ------------------------------------------------------------

ax3 = fig.add_axes(
    [0.07, 0.12, 0.37, 0.35]
)

temperatures = [
    current_temp,
    optimized_temp
]

ax3.bar(
    ["Current", "Optimized"],
    temperatures
)

ax3.set_ylabel(
    "Future Max Temperature (C)"
)

ax3.set_title(
    "What-if Optimization"
)

for i, value in enumerate(
    temperatures
):

    ax3.text(
        i,
        value + 0.25,
        f"{value:.2f} C",
        ha="center",
        fontsize=12
    )


# ------------------------------------------------------------
# 최종 추천
# ------------------------------------------------------------

ax4 = fig.add_axes(
    [0.53, 0.12, 0.42, 0.35]
)

ax4.axis("off")


if safety_met:

    safety_message = (
        "95 C PoC threshold achieved"
    )

else:

    safety_message = (
        "95 C threshold not achieved\n"
        "Best achievable condition selected"
    )


recommendation_text = (

    "DIGITAL TWIN RECOMMENDATION\n\n"

    f"Lot           : {lot_id} / {wafer_id}\n"
    f"Hotspot       : {hotspot}\n\n"

    f"Fan           : {fan_rpm} RPM\n"
    f"Coolant Temp  : {coolant_temp:.2f} C\n"
    f"Coolant Flow  : {coolant_flow:.3f} LPM\n\n"

    f"Temp Reduction: {temp_reduction:.3f} C\n\n"

    f"{safety_message}"

)

ax4.text(
    0,
    1,
    recommendation_text,
    va="top",
    fontsize=15,
    linespacing=1.45
)


plt.savefig(

    os.path.join(
        PPT_DIR,
        "00_ThermoStack_Final_OnePage.png"
    ),

    dpi=300
)

plt.close()


# ============================================================
# 7. 발표용 TXT 생성
# ============================================================

presentation_script = f"""
THERMOSTACK TWIN - FINAL RESULT

[1] DATA
Original virtual HBM-CPO process data: 1,000 rows
Thermal Digital Twin extension: educational synthetic PoC data

[2] FIRST ANALYSIS
HBM stack increase showed increasing HBM temperature.
HBM temperature showed positive correlation with TSV resistance.
CPO temperature showed positive correlation with optical loss.
FAIL samples showed higher Warpage and HBM temperature than PASS samples.

[3] TEMPERATURE AI
Target:
Future_Package_Max_Temp_10min_C

Best Model:
{model_name}

MAE:
{mae:.4f} C

RMSE:
{rmse:.4f} C

R2:
{r2:.4f}

[4] DIGITAL TWIN CASE
Lot:
{lot_id}

Wafer:
{wafer_id}

Predicted Hotspot:
{hotspot}

Current predicted future temperature:
{current_temp:.3f} C

Optimized predicted future temperature:
{optimized_temp:.3f} C

Temperature reduction:
{temp_reduction:.3f} C

[5] RECOMMENDED COOLING
Fan:
{fan_rpm} RPM

Coolant inlet temperature:
{coolant_temp:.2f} C

Coolant flow:
{coolant_flow:.3f} LPM

[6] IMPORTANT LIMITATION
95 C PoC threshold achieved:
{safety_met}

If False:
The system recommends the best achievable condition
within the explored operating range.

All extended thermal values and optimization results
are educational synthetic Digital Twin PoC results,
not actual FAB performance or equipment control values.
"""


with open(

    os.path.join(
        PPT_DIR,
        "00_Presentation_Key_Points.txt"
    ),

    "w",

    encoding="utf-8"

) as f:

    f.write(
        presentation_script
    )


# ============================================================
# 8. 완료
# ============================================================

print("\n" + "=" * 75)
print("08 Final Presentation Package 완료")
print("=" * 75)

print(
    f"\nPPT용 그래프 복사: "
    f"{len(copied_files)}개"
)

print("\n새 폴더:")
print("PPT_Assets")

print("\n핵심 파일:")

print(
    "PPT_Assets/00_ThermoStack_Final_OnePage.png"
)

print(
    "PPT_Assets/00_ThermoStack_Final_Summary.csv"
)

print(
    "PPT_Assets/00_Presentation_Key_Points.txt"
)

print("\n발표 핵심 결과:")

print(
    f"Temperature AI = "
    f"{model_name}"
)

print(
    f"MAE = "
    f"{mae:.3f} C"
)

print(
    f"R2 = "
    f"{r2:.4f}"
)

print(
    f"Hotspot = "
    f"{hotspot}"
)

print(
    f"Temperature = "
    f"{current_temp:.3f} "
    f"→ {optimized_temp:.3f} C"
)

print(
    f"Reduction = "
    f"{temp_reduction:.3f} C"
)

print(
    f"Recommended = "
    f"{fan_rpm} RPM / "
    f"{coolant_temp:.2f} C / "
    f"{coolant_flow:.3f} LPM"
)

print("\n완료!")