"""
demo_dp_small_example.py (Member 2) -- prints the DP table and the backtracking
steps for a tiny hand-made example (for the presentation: "visual illustration
of the DP table on a small example").
Run from the project root:  python demo/demo_dp_small_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.abnormality_scoring import DPParams, observation_costs, transition_costs
from src.backtracking import print_dp_steps
from src.dp_algorithm import viterbi
from src import visualization as viz
import pandas as pd


# 12 windows: normal, a short burst of fast rate, normal, then a slow stretch
hr = np.array([72, 75, 70, 118, 122, 119, 74, 71, 52, 48, 50, 73], float)
hr[6] = 103   # one borderline window (just above 100) inside the normal part

params = DPParams(switch_penalty=2.0)       # clearer example than the default
obs = observation_costs(hr, params)
trans = transition_costs(params)
path, total, D, B = viterbi(obs, trans)
print_dp_steps(hr, obs, trans, D, B, path)
print(f"\nTotal cost of the optimal sequence: {total:.2f}")


# Save the DP cumulative cost table (D) as CSV
states = ["Normal", "Tachycardia", "Bradycardia"]

dp_table_df = pd.DataFrame(
    D,
    columns=states
)

dp_table_df.insert(
    0,
    "Window",
    np.arange(len(hr))
)

out_csv = Path(__file__).resolve().parent.parent / "results" / "dp_output" / "figures" / "dp_table_small_example.csv"

out_csv.parent.mkdir(parents=True, exist_ok=True)

dp_table_df.to_csv(out_csv, index=False)

print("DP table CSV saved:", out_csv)

out = Path(__file__).resolve().parent.parent / "results" / "dp_output" / "figures"
viz.plot_dp_table(hr, D, path, out / "dp_table_small_example.png")
print("Figure saved:", out / "dp_table_small_example.png")
