# NeuroScan PRO

Streamlit app that trains and runs an Attention U-Net (PyTorch) to segment lower-grade glioma on brain MRI slices from the Kaggle LGG dataset.

![status](https://img.shields.io/badge/status-prototype-orange) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Status:** Prototype / portfolio project (single-file app, Arabic UI).

Live demo: https://github.com/khalaf780/neuroscan-pro

> This is a local Streamlit + PyTorch app that needs the dataset (and optionally a trained checkpoint) on disk, so the "demo" is to run it locally (see [Getting started](#getting-started)) unless it is deployed somewhere with the data available.

> **Research / education only. Not a medical device. Not for clinical use.**

## Screenshots

Screenshots go in [`docs/screenshots/`](docs/screenshots/) (none added yet).

<!-- ![Diagnosis tab](docs/screenshots/diagnosis.png) -->

## Features

Everything below is implemented in [`app.py`](app.py). The UI text is in Arabic.

- **Attention U-Net** (4 encoder levels, 1024-channel bottleneck, attention-gated skip connections, 3-channel input, 1-channel logit output) implemented from scratch in PyTorch.
- **Training tab** – trains inside the Streamlit UI on the dataset: configurable epochs (5-60), learning rate and batch size (2/4/8); AdamW + `BCEWithLogitsLoss`; random 70/15/15 train/val/test split; random horizontal-flip augmentation; per-epoch loss and **validation Dice** are printed, and the best-Dice weights are saved to `MODEL_PATH`.
- **Diagnosis tab** – upload a `jpg/jpeg/png/tif` slice, resized to 256x256, and get:
  - the original image,
  - a JET colour-map of the binary (threshold 0.5) prediction,
  - a green tumour overlay blended on the image,
  - approximate area (cm²), approximate volume (mm³) and a "model confidence" value (mean sigmoid probability over the whole image),
  - optional **PDF report** export via `fpdf2` (English text, optional patient name).
- **Data explorer tab** – slider to browse MRI/mask pairs found in `DATA_DIR`.
- **Tumour follow-up tab** – manually enter measured size + scan date and plot them as a line chart (session state only, not persisted).
- **Assistant tab** – a tiny keyword-based canned-answer box (no LLM, no network calls); guidance only.

### Known limitations (honest notes)

- Area and volume are rough estimates: area assumes a fixed 25 cm² field of view for the 256x256 image, and volume assumes 1 x 1 x 5 mm voxels. They are not calibrated to the real scan geometry.
- "Confidence" is the mean probability over all pixels, not a calibrated per-lesion confidence.
- Only Dice on a random validation split is computed (no IoU, no per-patient split, no test-set evaluation is run); the same slice-level split may leak slices from one patient across train/val.
- No trained checkpoint is shipped. Without one, `get_model()` returns randomly-initialised weights, so train first.

## Tech stack

| Area | Tools |
| --- | --- |
| UI | Streamlit |
| Deep learning | PyTorch, torchvision |
| Image handling | Pillow, OpenCV (headless), NumPy |
| Data / charts | pandas, Streamlit charts |
| Reports | fpdf2 |
| Data | Kaggle *LGG MRI Segmentation* (`mateuszbuda/lgg-mri-segmentation`) |

## Architecture

```mermaid
flowchart LR
    D[(DATA_DIR<br/>*.tif + *_mask.tif)] --> DS[BrainMRIDataset<br/>resize 256x256, hflip]
    DS --> TR[Training tab<br/>AdamW + BCE, val Dice]
    TR -->|best Dice| CK[(MODEL_PATH<br/>best_model.pth)]
    CK --> M[AttentionUNet]
    U[Uploaded MRI slice] --> M
    M --> P[Sigmoid > 0.5 mask]
    P --> V[Heat-map + overlay + area/volume]
    V --> PDF[PDF report]
```

## Project structure

```
neuroscan-pro/
├── app.py                  # whole app: model, dataset, training, inference, UI
├── requirements.txt
├── .env.example            # DATA_DIR / MODEL_PATH
├── tests/test_smoke.py     # static smoke tests (no torch needed)
├── docs/screenshots/       # put screenshots here
└── .github/workflows/ci.yml
```

## Getting started

Requirements: Python 3.10+ (Windows PowerShell commands shown).

```powershell
git clone https://github.com/khalaf780/neuroscan-pro.git
cd neuroscan-pro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Data / models

The dataset, checkpoints and images are **not** included in this repository (large, third-party data).

**Dataset:** [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (TCGA-LGG FLAIR abnormality masks, 110 patients).

With the Kaggle CLI (needs a Kaggle account and API token configured in `%USERPROFILE%\.kaggle\kaggle.json`):

```powershell
pip install kaggle
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation
Expand-Archive lgg-mri-segmentation.zip -DestinationPath .
```

Or download the zip manually from the Kaggle page and extract it into the project folder. Expected layout (the app globs `**/*.tif` recursively, and a slice is used only if `<name>_mask.tif` exists next to `<name>.tif`):

```
neuroscan-pro/
└── kaggle_3m/
    ├── data.csv
    ├── TCGA_CS_4941_19960909/
    │   ├── TCGA_CS_4941_19960909_1.tif
    │   ├── TCGA_CS_4941_19960909_1_mask.tif
    │   └── ...
    └── TCGA_CS_4942_19970222/ ...
```

If the data lives elsewhere, set `DATA_DIR` (below). **Model checkpoint:** none is provided; train one in the app (it is written to `best_model.pth`).

### Run

```powershell
streamlit run app.py
```

The app needs the dataset to start (it stops with an error if `DATA_DIR` is missing). Then:

1. Open the **🧪 التدريب (Training)** tab, choose epochs / learning rate / batch size, click **ابدأ / استكمل التدريب**. Best-Dice weights are saved to `MODEL_PATH` (`best_model.pth` by default). Training runs inside the UI; a GPU is strongly recommended.
2. Open **🏥 التشخيص (Diagnosis)**, upload an MRI slice. The checkpoint is loaded once at start-up (cached), so restart the app after training to use the new weights in the Diagnosis tab.

## Configuration

Environment variables (see [`.env.example`](.env.example); no secrets or API keys are required; the app does not read `.env` itself, so set them in the shell):

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `./kaggle_3m` (next to `app.py`) | Dataset folder |
| `MODEL_PATH` | `./best_model.pth` (next to `app.py`) | Checkpoint to load / save |

```powershell
$env:DATA_DIR = "D:\datasets\kaggle_3m"
$env:MODEL_PATH = "D:\models\best_model.pth"
streamlit run app.py
```

## Roadmap

- Split the single file into modules (model / data / UI) and add unit tests that run on CPU.
- Patient-level train/val/test split, IoU and test-set metrics, Dice+BCE loss.
- Real voxel spacing for area/volume and calibrated confidence.
- Reload the checkpoint right after training; English/Arabic UI toggle.
- Publish a sample checkpoint and screenshots; optional hosted demo.

## License

MIT, see [LICENSE](LICENSE). The LGG dataset has its own licence and terms on Kaggle/TCIA.

## Author

**Mahmoud Ahmed Khalaf** – AI & ML engineer, Cairo.
[LinkedIn](https://www.linkedin.com/in/mahmoudakhalaf)

## Disclaimer

Research / education only. Not a medical device. Not for clinical use.
