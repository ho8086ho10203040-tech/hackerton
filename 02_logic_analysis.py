import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# ============================================================
# 0. 기본 설정
# ============================================================

df = pd.read_csv("HBM_CPO_data.csv")
os.makedirs("results", exist_ok=True)

print("=" * 65)
print("ThermoStack - 1차 논리 검증")
print("=" * 65)


# ============================================================
# 1. HBM Temperature ↑ → TSV Resistance ↑
# ============================================================

data = df[["HBM_Temp_C", "TSV_Resistance_Ohm"]].dropna()

x = data["HBM_Temp_C"]
y = data["TSV_Resistance_Ohm"]

r, p = pearsonr(x, y)
slope, intercept = np.polyfit(x, y, 1)

print("\n[1] HBM Temperature → TSV Resistance")
print(f"Pearson r = {r:.4f}")
print(f"p-value   = {p:.6g}")

plt.figure(figsize=(8, 6))

plt.scatter(x, y, alpha=0.4)

x_line = np.linspace(x.min(), x.max(), 100)
plt.plot(x_line, slope * x_line + intercept, linewidth=2)

plt.xlabel("HBM Temperature (C)")
plt.ylabel("TSV Resistance (Ohm)")
plt.title(
    "HBM Temperature vs TSV Resistance\n"
    f"Pearson r = {r:.3f}, p = {p:.2e}"
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/03_HBM_Temp_vs_TSV_Resistance.png",
    dpi=300
)

plt.close()


# ============================================================
# 2. CPO Temperature ↑ → Optical Loss ↑
# ============================================================

data = df[["CPO_Temp_C", "Optical_Loss_dB"]].dropna()

x = data["CPO_Temp_C"]
y = data["Optical_Loss_dB"]

r2, p2 = pearsonr(x, y)
slope, intercept = np.polyfit(x, y, 1)

print("\n[2] CPO Temperature → Optical Loss")
print(f"Pearson r = {r2:.4f}")
print(f"p-value   = {p2:.6g}")

plt.figure(figsize=(8, 6))

plt.scatter(x, y, alpha=0.4)

x_line = np.linspace(x.min(), x.max(), 100)
plt.plot(x_line, slope * x_line + intercept, linewidth=2)

plt.xlabel("CPO Temperature (C)")
plt.ylabel("Optical Loss (dB)")
plt.title(
    "CPO Temperature vs Optical Loss\n"
    f"Pearson r = {r2:.3f}, p = {p2:.2e}"
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/04_CPO_Temp_vs_Optical_Loss.png",
    dpi=300
)

plt.close()


# ============================================================
# 3. Warpage ↑ → Yield 악화 경향
# ============================================================

print("\n[3] Warpage → Yield Result")

warpage_summary = (
    df.groupby("Yield_Result")["Warpage_um"]
    .agg(["mean", "median", "std", "count"])
    .round(3)
)

print(warpage_summary)

yield_labels = [
    label for label in ["PASS", "FAIL"]
    if label in df["Yield_Result"].unique()
]

box_data = [
    df.loc[df["Yield_Result"] == label, "Warpage_um"].dropna()
    for label in yield_labels
]

plt.figure(figsize=(8, 6))

plt.boxplot(
    box_data,
    tick_labels=yield_labels
)

plt.xlabel("Yield Result")
plt.ylabel("Warpage (um)")
plt.title("Warpage vs Yield Result")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/05_Warpage_vs_Yield.png",
    dpi=300
)

plt.close()


# ============================================================
# 4. HBM Temperature ↑ → Yield 악화 경향
# ============================================================

print("\n[4] HBM Temperature → Yield Result")

temp_summary = (
    df.groupby("Yield_Result")["HBM_Temp_C"]
    .agg(["mean", "median", "std", "count"])
    .round(3)
)

print(temp_summary)

box_data = [
    df.loc[df["Yield_Result"] == label, "HBM_Temp_C"].dropna()
    for label in yield_labels
]

plt.figure(figsize=(8, 6))

plt.boxplot(
    box_data,
    tick_labels=yield_labels
)

plt.xlabel("Yield Result")
plt.ylabel("HBM Temperature (C)")
plt.title("HBM Temperature vs Yield Result")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/06_HBM_Temp_vs_Yield.png",
    dpi=300
)

plt.close()


# ============================================================
# 5. 주요 변수 Correlation Heatmap
# ============================================================

columns = [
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
    "HBM_Bandwidth_GBps",
    "Failure_Probability",
    "Quality_Score"
]

columns = [c for c in columns if c in df.columns]

corr = df[columns].corr()

plt.figure(figsize=(15, 12))

img = plt.imshow(
    corr,
    vmin=-1,
    vmax=1,
    aspect="auto"
)

plt.colorbar(img, label="Correlation")

plt.xticks(
    range(len(columns)),
    columns,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(columns)),
    columns,
    fontsize=8
)

for i in range(len(columns)):
    for j in range(len(columns)):
        plt.text(
            j,
            i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=6
        )

plt.title("ThermoStack - Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "results/07_Correlation_Heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# 6. Target별 상관관계 TOP 변수 출력
# ============================================================

print("\n[5] HBM Temperature와 상관관계가 높은 변수")

hbm_corr = (
    corr["HBM_Temp_C"]
    .drop("HBM_Temp_C")
    .sort_values(key=abs, ascending=False)
)

print(hbm_corr.head(8).round(3))


print("\n[6] Failure Probability와 상관관계가 높은 변수")

failure_corr = (
    corr["Failure_Probability"]
    .drop("Failure_Probability")
    .sort_values(key=abs, ascending=False)
)

print(failure_corr.head(8).round(3))


# ============================================================
# 완료
# ============================================================

print("\n" + "=" * 65)
print("1차 논리 검증 완료")
print("=" * 65)

print("""
results 폴더에 추가된 파일:

03_HBM_Temp_vs_TSV_Resistance.png
04_CPO_Temp_vs_Optical_Loss.png
05_Warpage_vs_Yield.png
06_HBM_Temp_vs_Yield.png
07_Correlation_Heatmap.png
""")