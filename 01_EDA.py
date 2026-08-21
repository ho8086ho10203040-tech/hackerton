import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 데이터 불러오기
# =========================

df = pd.read_csv("HBM_CPO_data.csv")

print("=" * 60)
print("HBM Stack → HBM Temperature 분석")
print("=" * 60)

# =========================
# 2. 적층별 평균 온도 계산
# =========================

summary = (
    df.groupby("HBM_Stack_Hi")["HBM_Temp_C"]
    .agg(["mean", "median", "std", "count"])
    .round(3)
)

print("\n[적층별 HBM 온도]")
print(summary)

# =========================
# 3. 결과 폴더 생성
# =========================

os.makedirs("results", exist_ok=True)

# =========================
# 4. Box Plot
# =========================

stack_values = sorted(df["HBM_Stack_Hi"].unique())

box_data = [
    df.loc[df["HBM_Stack_Hi"] == stack, "HBM_Temp_C"]
    for stack in stack_values
]

plt.figure(figsize=(8, 6))

plt.boxplot(
    box_data,
    tick_labels=[str(x) for x in stack_values]
)

plt.xlabel("HBM Stack (Hi)")
plt.ylabel("HBM Temperature (C)")
plt.title("HBM Stack vs HBM Temperature")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/01_HBM_Stack_vs_Temperature_Boxplot.png",
    dpi=300
)

plt.show()

# =========================
# 5. 평균 온도 그래프
# =========================

mean_temp = (
    df.groupby("HBM_Stack_Hi")["HBM_Temp_C"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(8, 6))

plt.plot(
    mean_temp.index,
    mean_temp.values,
    marker="o",
    linewidth=2
)

for x, y in zip(mean_temp.index, mean_temp.values):
    plt.text(
        x,
        y + 0.2,
        f"{y:.2f} C",
        ha="center"
    )

plt.xlabel("HBM Stack (Hi)")
plt.ylabel("Average HBM Temperature (C)")
plt.title("Average HBM Temperature by Stack Height")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/02_HBM_Stack_Average_Temperature.png",
    dpi=300
)

plt.show()

print("\n분석 완료!")
print("results 폴더를 확인하세요.")