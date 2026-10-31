# MACE: Model-Adaptive Conformal Ensembles

Code for the article *MACE: Model-Adaptive Conformal Ensembles for Uncertainty Quantification of Autoregressive Neural Surrogates* (L. Burnett and D. Price).

A ten-member ensemble of LSTM networks forecasts the 15 outputs of a reduced heat-pipe microreactor plant model (Modelica, simulated in Dymola) over 200 s, step by step, with each member feeding back its own predictions. MACE turns the ensemble mean and spread into prediction bands by split conformal prediction with the score |y − μ| / (σ + ε). The bands are calibrated for one of three coverage events: pointwise (Horizon), whole trajectory of each output (Trajectory), or all outputs over the whole forecast (Joint). They are compared with conformal bands built from the absolute error alone (Abs). The surrogate is trained and calibrated on stochastic drum-angle controls and then tested on operation-informed maneuvers, with the stochastic calibration transferred and with recalibration on the new controls.

This repository reproduces every figure and table in the article that is computed from data, and the numbers quoted in the text. Figures, tables and numbers are computed from the saved ensemble forecasts in the data archive; they do not rerun the networks or the simulator (except Table E.1 and the validation outlier, which rerun the networks). It also contains the full pipeline that produced those forecasts: control generation, simulation, data set construction, training, and forecasting.

## Repository layout

```
src/mace_uq/          Python package
  conformal.py        scores, quantiles, bands, coverage, width, interval score
  metrics.py          paired bootstrap over test trajectories, spread groups
  io.py, paths.py     saved forecasts, scaler, split manifests, data root
  plotting.py         figure style, method colors, output names and units
  tables.py           per-output band metrics and LaTeX table rows
  controls/           stochastic (Matern-5/2 velocity) and operation-informed (B/C/D/F) drum controls
  simulate/dymola.py  batch simulation through the Dymola Python interface
  data/               data set construction, train/val/cal/test splits, min-max scaling
  model.py            LSTM network and checkpoint loading
  training.py         bagged ensemble training
  rollout.py          recursive ensemble forecast
scripts/
  figures/            one script per figure (fig04 ... fig11, plus Fig. D.1 in fig07)
  tables/             one script per table (table04 ... table10, tableB1, tableC1, tableE1)
  analysis/           numbers quoted in the text that are not in a table
  timing/             run-time measurements (Table C.1)
  pipeline/           01_controls ... 07_operational: from controls to forecasts
  reproduce.py        runs every level-1 script
  download_data.py    data archive download (placeholder) and check
configs/              settings of every pipeline stage, split manifests, operational maneuvers, scaler
checkpoints/          the ten trained ensemble members (model.pt, metadata, training history, seeds)
modelica/             the MicroreactorPK plant model
results/timing/       run times measured for the article (Table C.1)
```

## Installation

Python 3.11. For the figures, tables and numbers only:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
```

(on Windows, `.venv\Scripts\pip`). For forecasting, training and the rest of the pipeline, create the full environment, which adds PyTorch 2.2.2, scikit-learn and tqdm:

```bash
conda env create -f environment.yml
conda activate mace-uq
```

The default environment installs a CPU build of PyTorch on Windows. This is enough for every figure and table, which are computed from the saved forecasts. To reproduce the archived forecasts bit for bit (see [Pipeline](#pipeline)), optionally replace it with the CUDA 12.1 build, which was used for the archived forecasts:

```bash
pip install --force-reinstall --no-deps torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
```

Simulation (pipeline stages 01-02, the simulate stage of 07, and the Dymola timing scripts) also needs a licensed Dymola installation with its Python interface (`dymola.dymola_interface`) importable, and the Modelica Standard Library 4, which ships with Dymola. The compiled simulator (`dymosim.exe`) is not distributed: `scripts/timing/time_dymola.py` translates the model in its own working folder before timing it, and `scripts/tables/tableC1_timing.py --measured` needs that script's output.

Figures match the article exactly with matplotlib 3.10.8, which `requirements.txt` pins.

## Data

The data are not stored in this repository. They will be published on Zenodo with the article (DOI to be added). Set `MACE_DATA_ROOT` to the folder that holds the archive:

```bash
export MACE_DATA_ROOT=/path/to/mace-data       # Windows: set MACE_DATA_ROOT=C:\path\to\mace-data
python scripts/download_data.py --check        # lists which files are present
```

Layout under the data root:

| Path | Contents | Used by |
|---|---|---|
| `ml_results/mace_stochastic_corrected_forecasts_v1/{calibration,test}_ensemble_forecasts_audit.h5` | ensemble forecasts of the 1,000 stochastic calibration and 2,000 stochastic test trajectories | level 1 |
| `ml_results/mace_operational_validation_v1/forecasts/operational_{cal,test}.h5` | ensemble forecasts of the 1,000 + 2,000 operation-informed trajectories | level 1 |
| `ml_results/mace_operational_validation_v1/{profiles,simulation}/` | operation-informed control tables and simulator results | level 3 |
| `sim_profiles/batch_000{1,2,3}/` | simulator results of the 9,000 stochastic controls | Fig. 5, level 3 |
| `variography_profiles/batch_000{1,2,3}/` | the 9,000 stochastic control trajectories | Fig. 4, velocity check, level 3 |
| `datasets/scaled_split/...h5` | windowed, split and min-max scaled data set | level 2 |

Each forecast file holds one group per trajectory with the simulator response, the ten member forecasts, and the ensemble mean and spread (population standard deviation) in scaled and physical units. Outputs are scaled by the minimum and range of each output over the training split (`configs/scaler.json`).

Generated files go to `outputs/` in the repository (or `MACE_OUTPUT_DIR`): `outputs/figures/`, `outputs/tables/` (LaTeX, CSV, JSON), and `outputs/numbers/` (JSON). The four forecast sets are read once into `outputs/cache/forecasts.npz`.

## Reproducing the article

Three levels, each adding requirements:

1. **Figures, tables and numbers** from the saved forecasts. NumPy, SciPy, h5py and matplotlib only. `python scripts/reproduce.py` runs all of them (`--skip-slow` skips the two scripts that read every simulation or control file).
2. **Forecasts and the reactivity diagnostic.** Adds PyTorch, the checkpoints and the scaled data set.
3. **Full pipeline.** Adds training (a CUDA GPU) and simulation (Dymola).

### Figures

Figs. 1-3 (network diagram, calibration flowchart, plant schematic) are drawings and are not generated here.

| Article | Script | Level |
|---|---|---|
| Fig. 4, control trajectory sampling | `scripts/figures/fig04_control_sampling.py` | 1 |
| Fig. 5, simulated training trajectories | `scripts/figures/fig05_training_dataset.py` | 1 |
| Fig. 6, operation-informed controls | `scripts/figures/fig06_operational_controls.py` | 1 (no data needed) |
| Fig. 7 and Fig. D.1, representative stochastic test trajectory | `scripts/figures/fig07_stochastic_representative.py` | 1 |
| Fig. 8, bands on the stochastic test set | `scripts/figures/fig08_stochastic_uq.py` | 1 |
| Fig. 9, spread, error, width and coverage by spread group | `scripts/figures/fig09_spread_error.py` | 1 |
| Fig. 10, representative operation-informed test trajectories | `scripts/figures/fig10_operational_representatives.py` | 1 |
| Fig. 11, transfer of the stochastic calibration | `scripts/figures/fig11_transfer_failure.py` | 1 |

### Tables

Tables 1-3 and A.1-A.3 list settings and plant parameters; their values are in `configs/training.json`, `src/mace_uq/model.py`, `src/mace_uq/controls/operational.py`, and the Modelica model.

| Article | Script | Level |
|---|---|---|
| Table 4, forecast accuracy | `scripts/tables/table04_forecast_accuracy.py` | 1 |
| Table 5, stochastic test set, Horizon and Trajectory bands | `scripts/tables/table05_stochastic_uq.py` | 1 |
| Table 6, stochastic test set, Joint bands | `scripts/tables/table06_joint_uq.py` | 1 |
| Table 7, operation-informed test set, transferred calibration, Horizon and Trajectory bands | `scripts/tables/table07_operational_transfer.py` | 1 |
| Table 8, operation-informed test set, Joint bands, transferred and recalibrated | `scripts/tables/table08_operational_joint.py` | 1 |
| Table 9, operation-informed test set, recalibrated, Horizon and Trajectory bands | `scripts/tables/table09_operational_recalibration.py` | 1 |
| Table 10, recalibrated minus transferred, paired bootstrap | `scripts/tables/table10_operational_paired.py` | 1 |
| Table B.1, selection of the floor ε | `scripts/tables/tableB1_floor_selection.py` | 1 |
| Table C.1, run times | `scripts/timing/*.py`, then `scripts/tables/tableC1_timing.py` | 1 from `results/timing/`; measuring needs Dymola and torch |
| Table E.1, reactivity diagnostic | `scripts/analysis/reactivity_rollout.py`, then `scripts/tables/tableE1_reactivity.py` | 2 |

### Numbers in the text

| Numbers | Script (output in `outputs/numbers/`) |
|---|---|
| Width and interval-score reductions with bootstrap intervals; whole-trajectory and joint coverage of the Horizon bands | `scripts/analysis/stochastic_bootstrap.py` |
| Fig. 7 selection and the values described with it | `fig07_stochastic_representative.py` (`fig07.json`) |
| Coverage ranges in Fig. 8 and its sampling standard deviation | `fig08_stochastic_uq.py` (`fig08.json`) |
| Spread-group values of Fig. 9 | `fig09_spread_error.py` (`fig09.json`) |
| Misses in Fig. 10 and the counts in its caption | `fig10_operational_representatives.py` (`fig10.json`) |
| Per-output transfer coverage and window counts of Fig. 11 | `fig11_transfer_failure.py` (`fig11.json`) |
| Concentration of Horizon misses across output trajectories | `scripts/analysis/miss_concentration.py` |
| Floor and tail diagnostics by spread group | `scripts/analysis/spread_group_diagnostics.py` |
| Transfer quantiles, error and spread after a change in drum velocity, miss rates by time since the change | `scripts/analysis/transfer_mechanism.py` |
| Largest drum velocity of the stochastic controls | `scripts/analysis/control_velocity_check.py` |
| Validation trajectory outside the training angle range | `scripts/analysis/validation_outlier.py` (level 2) |

## Pipeline

Each stage reads its settings from `configs/` and writes under the data root (stages 01-02, 04) or `outputs/` (05-07), so the stored archive is never overwritten.

| Stage | Script | Config |
|---|---|---|
| Stochastic controls (Matérn-5/2 velocity, ℓ = 10 s, terminal SD 2.5°) | `pipeline/01_controls.py` | `controls_batch_000{1,2,3}.json` |
| Simulation, 200 s, DASSL, tolerance 1e-4, output every 0.4 s | `pipeline/02_simulate.py` | same |
| Train/val/cal/test split of the 9,000 runs (5,000/1,000/1,000/2,000) | `pipeline/03_splits.py` | `splits/` (`--check` compares) |
| Windowed data set (lookback 12) and min-max scaling | `pipeline/04_dataset.py` | `dataset.json`, `steady_state.json` |
| Bagged ensemble training (10 members, 70% subsets) | `pipeline/05_train.py` | `training.json` |
| Stochastic forecasts | `pipeline/06_forecast_stochastic.py` | `forecasts_stochastic.json` |
| Operation-informed controls, simulation and forecasts | `pipeline/07_operational.py --stage generate|simulate|forecast` | `operational.json`, `operational_manifest.json` |

The stochastic controls are regenerated byte for byte (stage 01) only with an MKL-backed NumPy 1.26.4, which was used to generate them; with an OpenBLAS-backed NumPy the sampled angles differ by up to about 1e-7 degrees, because the sampler factorizes a nearly singular covariance. The forecasts in the archive were run on a CUDA GPU with one CPU thread. Bit-identical forecasts need CUDA: `06` and `07` then reproduce the archived files exactly. On a CPU the forecasts differ from the archived ones by up to 1e-5 in scaled space.

## Citation

See `CITATION.cff`. The article DOI and the data archive DOI will be added on publication.

## License

MIT, see `LICENSE`. The Modelica Standard Library and Dymola are not part of this repository.
