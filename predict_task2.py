"""Run an exported Task 2 GRU with a measured history and requested forecast days."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "battery_aging_agent_workspace/models/gru_task1_original_like"))
from battery_model import BatteryModel


def predict(profile, days, soh, future_days):
    days, soh, future = (np.asarray(x, dtype=float) for x in (days, soh, future_days))
    n = profile["history"]
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in (days, soh, future)):
        raise ValueError("Inputs must be finite one-dimensional arrays")
    if len(days) != n or len(soh) != n or not len(future):
        raise ValueError(f"Provide exactly {n} history observations and at least one forecast day")
    if (np.diff(days) < 0).any() or (np.diff(future) <= 0).any() or future[0] < days[-1]:
        raise ValueError("Supply observations and forecast days in chronological order")
    # Training loads data in __init__. The architecture builder needs only the loss method.
    architecture = BatteryModel.__new__(BatteryModel)
    model = architecture.build_model(2, 1, profile["layers"], profile["lr"])[0]
    model.load_weights(ROOT / profile["weights"])
    scale = profile["time_scale_days"]
    overlap = profile["overlap"]
    encoder = np.column_stack((soh, days / scale))[None].astype("float32")
    decoder = np.concatenate((days[-overlap:], future))[None, :, None].astype("float32") / scale
    result = model((encoder, decoder), training=False).numpy()[0, overlap:, 0]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite forecast")
    return result.tolist()


if __name__ == "__main__":
    profiles = json.loads((ROOT / "profiles.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(profiles), default="task2_sparse24_k2e_soc50")
    parser.add_argument("--input", type=Path, help="JSON with days, soh and future_days (default: synthetic smoke test)")
    args = parser.parse_args()
    profile = profiles[args.scenario]
    if args.input:
        inputs = json.loads(args.input.read_text(encoding="utf-8-sig"))
    else:
        n = profile["history"]
        inputs = dict(days=list(range(n)), soh=np.linspace(1.0, 0.96, n).tolist(), future_days=list(range(n, n + 3)))
    print(json.dumps(dict(scenario=args.scenario, synthetic=args.input is None, future_days=inputs["future_days"], predicted_soh=predict(profile, **inputs))))
