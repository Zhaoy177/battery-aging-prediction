# Battery aging prediction — Task 2

Forecast battery state of health (SOH) from a measured capacity history. The 18 published scenarios cover three cell types, target temperatures of 24, 45 and 60 °C, and initial states of charge of 50% and 100%. Each formal experiment selected a GRU model. A Time-LLM model was trained as a comparison.

**[Download the complete Task 2 package](https://github.com/Zhaoy177/battery-aging-prediction/releases/download/task2-complete-v2/task2_complete_v2.zip)** for the source, training data, pretrained models, ablation checkpoints, and Windows x64 offline installers. Extract it into an empty directory. On Windows, a short path such as `E:\PEEC\task2` works well.

**For a new Linux server account**, cloning the default branch is sufficient for GRU inference and retraining the formal experiments. The training data, GRU weights, and BERT backbone are tracked in Git. The additional comparison and ablation checkpoints are in the complete package. All commands below start in the repository or extracted package directory.

## Run your first forecast on Linux

In a MobaXterm SSH session, run the following on the server. If you extracted the complete package, change to its directory and start at the virtual environment command.

```bash
git clone https://github.com/Zhaoy177/battery-aging-prediction.git
cd battery-aging-prediction
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
MPLBACKEND=Agg python predict_task2.py --scenario task2_sparse24_k2e_soc50
```

Use CPython 3.10 on x86-64 Linux with venv support and internet access for the first package installation. In a later SSH session, activate the same environment again. The final output line is JSON. The default example uses synthetic input and forecasts days 100, 101 and 102, with predicted SOH values approximately 0.95823, 0.95764 and 0.95704.

## Predict using a measured cell history

Run `python predict_task2.py --help` to list scenarios. The keys in [profiles.json](profiles.json) give each scenario's history length and training-time normalization. Upload a UTF-8 JSON file named `input.json` with three numeric arrays:

| Field | Meaning |
| --- | --- |
| `days` | Elapsed days from the start of the experiment, in chronological order. Supply exactly the scenario's history length. |
| `soh` | Relative capacities aligned with those days. A value of 0.96 means 96%. |
| `future_days` | Forecast days, in increasing order after the observed history. |

```bash
python -c 'import json; print(json.load(open("profiles.json"))["task2_sparse24_k2e_soc50"]["history"])'
MPLBACKEND=Agg python predict_task2.py --scenario task2_sparse24_k2e_soc50 --input input.json > forecast.json
```

In MobaXterm, use the left-hand SFTP browser to transfer input.json to the current remote directory or download forecast.json to your computer. See the [MobaXterm guide](README_MobaXterm.md) and [plain-text command list](Task2_Linux_Commands.txt).

## Prepare the data and train on Linux

With the virtual environment active, install the Linux CPU version of PyTorch first, then the training dependencies. Extract the 13 source tables at the project root and build the three temperature bundles. The builder generates a manifest with the train, validation and test IDs for all 18 scenarios. Rebuild it after moving directories because it records local absolute paths.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-training.txt
python -m pip check
python -m zipfile -e data/task2_training_inputs.zip .
python battery_aging_agent_workspace/product/build_task2_multichem_bundles.py
```

Run one scenario for one epoch per training stage to check the complete pipeline, including model selection and evaluation:

```bash
export MPLBACKEND=Agg OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
python battery_aging_agent_workspace/product/run_task2_multichem_suite.py \
  --only task2_sparse24_k2e_soc50_product_bundle \
  --gru-epochs 1 --tinybert-epochs 1 --tinybert-baseline-epochs 1
```

For the formal schedule across all 18 scenarios, run the same script without arguments. It uses 180 GRU epochs, 80 Time-LLM epochs and 3,000 global baseline epochs by default. Run suites sequentially in a given checkout because they share working inputs. Each run replaces the output for its job name. The published GRU checkpoints live separately under `checkpoints/`.

Results are written to `battery_aging_agent_workspace/product/output/`. The suite summary is `task2_multichem_suite_summary.json`. The training input archive is **32,884,219 bytes** compressed, **1,165,947,214 bytes** extracted. Allow additional disk space for generated bundles, job snapshots and plots. [Download only the training inputs](https://github.com/Zhaoy177/battery-aging-prediction/raw/refs/heads/main/data/task2_training_inputs.zip).

## Windows x64 offline setup

Extract the complete release. Install the bundled 64-bit Python 3.10 and Microsoft VC++ runtime from `installers/` if needed. Open PowerShell in the directory containing `predict_task2.py` and run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r windows-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe predict_task2.py
```

## Package contents

| Path | Contents |
| --- | --- |
| `checkpoints/`, `profiles.json` | 18 formal GRU weight files and their inference settings |
| `data/task2_training_inputs.zip` | Raw metadata, original and enhanced measurements, and the 94%, 96% and 98% SOH splits |
| `battery_aging_agent_workspace/` | Experiment builder, model definitions, training and analysis scripts |
| `Data_Comparison (Task 2)/` | Historical preprocessing, modeling and result-processing code |
| `hf_cache/` | Local BERT backbone used by the formal training pipeline |
| `reference_models/` (complete release) | Saved formal model artifacts, including the 18 Time-LLM parameter heads and their baseline parameters |
| `ablation_weights/` (complete release) | 270 GRU ablation checkpoints, with an index mapping each to its experiment |
| `wheels/`, `installers/` (complete release) | Windows x64 offline environment |

With the training dependencies installed, run `python check_time_llm.py` from the complete package to check all 18 saved parameter heads on synthetic input. The formal GRU reference comparison is recorded in [verification.json](verification.json). Earlier exploratory notebooks may depend on additional input artifacts from their original experiments.
