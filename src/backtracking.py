"""
backtracking.py  (Member 2)

Recovers the optimal state sequence from the DP tables and can print the
whole DP table + backtracking steps for a small example (used in the
presentation / report to "visualise the DP table").
"""
import numpy as np

from src.abnormality_scoring import STATE_SHORT, STATE_NAMES


def backtrack(D, B):
    """
    Walk the back-pointers from the best last state to window 0.

        s_{T-1} = argmin_s D[T-1, s]
        s_{t-1} = B[t, s_t]            for t = T-1, ..., 1
    """
    T = D.shape[0]
    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmin(D[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    return path


def print_dp_steps(hr_bpm, obs, trans, D, B, path):
    """Print the DP table, the back-pointers and the backtracking steps."""
    T, S = D.shape
    names = [STATE_SHORT[s] for s in range(S)]

    print("\nTransition cost matrix (rows = from, cols = to)")
    print("      " + "".join(f"{n:>8}" for n in names))
    for p in range(S):
        print(f"  {names[p]:>3} " + "".join(f"{trans[p, s]:8.2f}" for s in range(S)))

    print("\nDP table  D[t, s] = obs[t, s] + min_p( D[t-1, p] + trans[p, s] )")
    print("  (in brackets: the previous state p chosen = back-pointer)")
    header = f"{'t':>3} {'HR':>6} | " + " | ".join(f"{'obs '+n:>8} {'D '+n:>10}" for n in names)
    print(header)
    for t in range(T):
        cells = []
        for s in range(S):
            bp = "-" if B[t, s] < 0 else STATE_SHORT[int(B[t, s])]
            cells.append(f"{obs[t, s]:8.2f} {D[t, s]:7.2f}({bp})")
        hr_txt = "  n/a" if not np.isfinite(hr_bpm[t]) else f"{hr_bpm[t]:6.1f}"
        print(f"{t:3d} {hr_txt:>6} | " + " | ".join(cells))

    print("\nBacktracking")
    last = T - 1
    print(f"  t={last}: cheapest final cost is D[{last}, {names[path[last]]}]"
          f" = {D[last, path[last]]:.2f}  -> state {STATE_NAMES[path[last]]}")
    for t in range(T - 1, 0, -1):
        print(f"  t={t}: state {names[path[t]]}, back-pointer says the window"
              f" before was {names[path[t - 1]]}")
    print("\nOptimal sequence:", " ".join(STATE_SHORT[int(s)] for s in path))
