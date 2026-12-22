# Fingerprint-Recognition-Engine

End-to-end fingerprint recognition system comparing a **classical minutiae-based engine** (Crossing Number + geometric matching) with a **PyTorch Siamese CNN engine**, sharing a single preprocessing pipeline and evaluation framework on the **FVC2004 B** subsets (`DB1_B`, `DB2_B`, `DB3_B`).

## Current Status

| Phase | Scope | Status |
| --- | --- | --- |
| **M0** | Environment, dataset loader, storage, manifests, tests, exploration notebook | **Complete** |
| **M1** | Shared 8-stage preprocessing pipeline, caching, visualization, notebooks `02`–`03` | **Complete** |
| **M2** | CN minutiae extraction, multi-rule validation, templates, notebooks `04`–`05` | **Complete** |
| **M3** | Baseline, Hough-voting, and RANSAC classical matchers, notebook `06` | **Complete** |
| **M4** | 1:1 verification & closed/open-set 1:N identification | **Complete** |
| **M5** | Engine-agnostic evaluation framework, full classical results, notebooks `07`–`08` | **Complete** |
| **M6** | PyTorch Siamese CNN, ablation, matched comparison, notebooks `09`–`10` | **Complete** |
| **M7** | Interactive multi-page Streamlit application & AppTests | **Complete** |
| **M8** | Final validation, 25-section report & compiled PDF | **Complete** |

## Project Structure

```text
Fingerprint-Recognition-Engine/
├── data/
│   ├── raw/            # Local FVC2004 B datasets (ignored by Git)
│   ├── processed/      # Cached preprocessing outputs (ignored by Git)
│   ├── templates/      # Extracted templates (ignored by Git)
│   └── manifests/      # Generated CSV manifests & validation JSON
├── notebooks/          # All 10 experimental notebooks completed & executed
├── src/
│   ├── data/           # Dataset models, loader, manifest generator (M0)
│   ├── storage/        # CSV, JSON, NPZ filesystem utilities (M0)
│   ├── preprocessing/  # Shared 8-stage pipeline & visualization (M1)
│   ├── classical/      # CN extraction, validation, templates (M2); matchers (M3); modes (M4)
│   ├── deep_learning/  # PyTorch Siamese CNN, samplers, trainer & inference (M6)
│   └── evaluation/     # Verification, identification, protocols & plots (M5)
├── app/                # Streamlit UI (M7)
├── experiments/        # Configs & saved results
├── tests/              # Unit & integration test suite
└── docs/               # Phase documentation & logs
```

## Quickstart (M0)

Use the `ml_dl` conda environment (Python 3.12):

```bash
conda activate ml_dl

# Regenerate FVC2004 B CSV manifests and validation report
python -m src.data.manifest

# Run test suite (93 tests)
pytest

# Launch interactive Streamlit app
streamlit run app/Home.py

# Regenerate all 15 report figures and the 13-page PDF report
python -m src.evaluation.build_report
```

## Documentation

- [Universal Project Report (Markdown)](docs/PROJECT_REPORT.md)
- [Universal Project Report (PDF)](docs/Fingerprint_Recognition_System_Report.pdf)
- [Architecture](docs/architecture.md)
- [Dataset Documentation](docs/dataset_documentation.md)
- [Preprocessing Pipeline](docs/preprocessing.md)
- [Minutiae Extraction & Validation](docs/minutiae_extraction.md)
- [Classical Matching](docs/matching.md)
- [Verification (1:1)](docs/verification.md)
- [Identification (1:N)](docs/identification.md)
- [Evaluation Framework](docs/evaluation.md)
- [Deep Learning Engine](docs/deep_learning.md)
- [Streamlit Application](docs/application.md)
- [Experiment Log](docs/experiment_log.md)
- [Development Log](docs/development_log.md)
- [Limitations](docs/limitations.md)
