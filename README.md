# NeuroAffect Dashboard

Subject-invariant EEG emotion recognition with a compact attention + domain-adaptation model, baseline benchmarks, a LOSO evaluation pipeline, and an interactive Streamlit dashboard.

Built on [TorchEEG](https://github.com/torcheeg/torcheeg).

## Overview

EEG emotion models often degrade on unseen subjects because of inter-subject variability. NeuroAffect pairs a small EEGNet backbone with temporal multi-head attention and an adversarial domain head trained with gradient reversal (DANN), so the representation learned from source subjects becomes less subject-specific.

- **Proposed model:** `EEGNetAttentionDANN` in `torcheeg/models/domain_adaption/eegnet_attention_dann.py`
- **Switches:** `use_attention`, `use_dann`; disabling DANN sets `domain_classifier = None`
- **Ablations:** `eegnet`, `eegnet_attention`, `eegnet_dann`, `proposed`
- **Baselines:** `EEGNet`, `DeepConvNet`, `Conformer`, `GRU`, `LSTM`, `Vanilla Transformer`, `CCNN`
- **Evaluation:** Leave-One-Subject-Out (LOSO) with accuracy, macro precision, macro recall, macro F1, and ROC-AUC in `eval_loso.py`

`--protocol strict` never uses the held-out subject in training (skipping DANN models); `--protocol transductive` gives DANN variants its unlabeled EEG as target data, with `--weight-domain` controlling the adversarial loss weight (`0` keeps target BatchNorm exposure without adversarial gradients).

## Dashboard

`dashboard/app.py` is a five-tab Streamlit app with a Didot/serif theme, the `#FFD8FF` / `#2EC4B6` / `#4361EE` palette, and a sidebar dark-mode toggle:

- **Results** - upload `eval_loso.py` CSVs; per-subject strip plots, summary with 95% CIs, paired Wilcoxon/Holm comparisons, before/after slope and difficulty heatmap, confidence reliability/ECE from `*_predictions.csv`, CSV download
- **Efficiency** - cost charts from `dashboard/benchmarks.json`, optionally scored by selected results
- **Signals** - DEAP sensor-level topomaps, 3D scalp, spectrogram, and spectrum; includes a clearly labelled synthetic test signal
- **Model analysis** - upload a checkpoint from `--save-dir`; prediction trace, electrode saliency, band-removal effect, temporal attention
- **Method** - strict vs transductive vs BatchNorm control, architecture diagram

Run locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

For Streamlit Cloud, use repository `anoushkapant/NeuroAffect-Dashboard`, branch `main`, main file `dashboard/app.py`. Root `requirements.txt` includes `streamlit==1.67.0`, `plotly==7.1.0`, `numpy>=1.24`, `scipy>=1.10`, `mne>=1.6`, and `torch>=2.0`. GitHub Pages serves static files only and cannot run this Streamlit app.

Cost figures come from synthetic forward-pass benchmarks; no placeholder accuracy numbers are shown.

## Synthetic CPU Benchmarks

Measured on CPU with batch size 16 and random tensors (forward pass only). Data is stored in `dashboard/benchmarks.json`.

| Model | Parameters | GFLOPs | ms/batch | Input shape |
| --- | ---: | ---: | ---: | --- |
| EEGNet | 1,744 | 0.0697 | 4.649 | 16 x 1 x 32 x 128 |
| DeepConvNet | 154,127 | 0.1525 | 11.768 | 16 x 1 x 32 x 128 |
| Conformer | 201,346 | 0.2853 | 2.795 | 16 x 1 x 32 x 128 |
| EEGNet-Attention-DANN | 4,084 | 0.0699 | 4.738 | 16 x 1 x 32 x 128 |
| GRU | 43,906 | 0.1766 | 5.371 | 16 x 32 x 128 |
| LSTM | 58,498 | 0.2358 | 6.873 | 16 x 32 x 128 |
| Vanilla Transformer | 30,594 | 0.2115 | 7.933 | 16 x 32 x 128 |
| CCNN | 6,233,602 | 2.5587 | 25.192 | 16 x 4 x 9 x 9 |

The proposed model adds 2,340 parameters over EEGNet (1,744 -> 4,084) while keeping compute nearly identical. `DeepConvNet` is defined locally in the evaluation/benchmark scripts rather than packaged in TorchEEG.

## LOSO Evaluation

DEAP data is not included in this repository. Download it from `https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html` and arrange it as `data_preprocessed_python/s01.dat` ... `s32.dat`.

```bash
python eval_loso.py --data-path ./data_preprocessed_python --protocol transductive \
  --output ./loso_results.csv --save-dir ./checkpoints
```

The evaluator subtracts the 3 s pre-video baseline, writes per-window `loso_results_predictions.csv` for the dashboard's reliability chart, and can save `proposed`, `eegnet_attention`, and `eegnet_dann` checkpoints for the Model analysis tab.

Synthetic smoke tests of the pipeline completed end-to-end, but their chance-level accuracies are not meaningful; real DEAP results are pending the dataset.

## Model Tests

```bash
python -m unittest test.models.domain_adaption.test_eegnet_attention_dann -v
```

All 6 model tests pass, covering forward shape, ablation switches, domain prediction, and the disabled-DANN error path.

## Repository Layout

- `torcheeg/models/domain_adaption/` - `EEGNetAttentionDANN` implementation and exports
- `test/models/domain_adaption/` - model unit tests
- `eval_loso.py` - LOSO evaluator, baselines, ablations, metric export
- `dashboard/app.py` - Streamlit dashboard entry point
- `dashboard/theme.py` - palette, Didot typography, dark/light CSS, Plotly styling
- `dashboard/charts.py` - slope/difficulty charts and confidence reliability
- `dashboard/signals.py` - DEAP sensor-level signal views
- `dashboard/model_view.py` - checkpoint analysis (saliency, bands, attention)
- `dashboard/benchmarks.json` - synthetic CPU benchmark measurements
- `dashboard/.streamlit/config.toml` - Streamlit theme defaults
- `docs/source/torcheeg.models.rst` - domain adaptation model docs section

## Credits

This project builds on [TorchEEG](https://github.com/torcheeg/torcheeg) for EEG datasets, transforms, models, and trainers, and retains its upstream modules, examples, and tests. See the [TorchEEG paper](https://www.sciencedirect.com/science/article/pii/S0957417424004159) for the original library.

Some upstream flow/GAN/GNN/ATCNet tests have pre-existing failures unrelated to the NeuroAffect additions.
