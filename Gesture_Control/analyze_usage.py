"""Turn logs/usage_log.csv into charts and a summary (also usable in Power BI / Tableau)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import LOG_PATH

if not os.path.exists(LOG_PATH):
    raise SystemExit("No log yet. Run main.py and use some gestures first.")

os.makedirs("reports", exist_ok=True)
df = pd.read_csv(LOG_PATH, parse_dates=["timestamp"])
acts = df[~df["action"].astype(str).str.startswith("Mode:") & df["action"].notna()].copy()
if acts.empty:
    raise SystemExit("The log has no actions yet.")
acts["hour"] = acts["timestamp"].dt.hour

top = acts["action"].value_counts()
by_mode = acts["mode"].value_counts()
by_hour = acts.groupby("hour").size()
conf = acts[acts["gesture"] != "-"].groupby("gesture")["confidence"].mean().sort_values()

print("Sessions:", df["session"].nunique(), "| Actions:", len(acts))
print("\nTop actions:\n", top.head(5))
print("\nUsage by mode:\n", by_mode)
print("\nAverage confidence per gesture:\n", conf.round(3))

top.to_csv("reports/action_summary.csv", header=["count"])

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
top.head(10).sort_values().plot.barh(ax=ax[0, 0], color="#1f77b4"); ax[0, 0].set_title("Most used actions")
by_mode.plot.pie(ax=ax[0, 1], autopct="%1.0f%%"); ax[0, 1].set_ylabel(""); ax[0, 1].set_title("Usage by mode")
by_hour.plot.bar(ax=ax[1, 0], color="#2ca02c"); ax[1, 0].set_title("Actions by hour of day"); ax[1, 0].set_xlabel("Hour")
conf.plot.barh(ax=ax[1, 1], color="#ff7f0e"); ax[1, 1].set_title("Avg recognition confidence"); ax[1, 1].set_xlim(0, 1)
plt.tight_layout()
plt.savefig("reports/usage_dashboard.png", dpi=150)
print("\nSaved reports/usage_dashboard.png and reports/action_summary.csv")
