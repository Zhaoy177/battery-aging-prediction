"""Offline parameter-head forward check for all 18 official Time-LLM models."""
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch


def main():
    torch.set_num_threads(2)
    workspace = ROOT / "battery_aging_agent_workspace"
    nb = json.loads((workspace / "models/tinybert/Time_LLM_v3.ipynb").read_text(encoding="utf8"))
    code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"][-1]["source"]
    namespace = {"__name__": "task2_tinybert"}
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "model"
        scratch.mkdir()
        try:
            os.chdir(scratch)
            exec(compile("".join(code), "Time_LLM_v3.ipynb", "exec"), namespace)
        finally:
            os.chdir(previous)
    for scenario in json.loads((ROOT / "profiles.json").read_text()):
        folder = ROOT / "reference_models" / scenario
        if not folder.is_dir():
            raise SystemExit("Extract the complete Task 2 release ZIP to access reference_models/.")
        checkpoint = torch.load(next(folder.rglob("*.pt")), map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        net = namespace["TimeLLMParamHead"](config["backbone"]).eval()
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        with torch.inference_mode():
            output = net(torch.zeros(1, config["pre_context_len"], 8), torch.zeros(1, 9))
        assert output.shape == (1, config["param_dim"]) and torch.isfinite(output).all()
        print(scenario, "OK", flush=True)


if __name__ == "__main__":
    main()
