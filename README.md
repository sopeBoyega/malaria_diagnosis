# Malaria Cell Classification

A small ResNet trained to classify **pre-segmented red blood cell images** from Giemsa-stained
thin blood smears as *Parasitized* or *Uninfected*.

Built following the PyImageSearch tutorial
[Deep learning and medical image analysis with Keras](https://pyimagesearch.com/2018/12/03/deep-learning-and-medical-image-analysis-with-keras/),
using the NIH/LHNCBC malaria cell images dataset.

> **This is not a malaria diagnostic.** It classifies single, already-cropped cells.
> See [Intended use and limitations](#intended-use-and-limitations) before drawing any
> conclusions from the accuracy number.

## Results

50 epochs, evaluated on the held-out test split (5,512 cells the model never saw):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Parasitized | 0.9856 | 0.9560 | 0.9706 | 2,726 |
| Uninfected | 0.9582 | 0.9864 | 0.9721 | 2,786 |
| **Accuracy** | | | **0.9713** | 5,512 |

Confusion matrix (rows = true, columns = predicted):

|  | → Parasitized | → Uninfected |
|---|---|---|
| **Parasitized** | 2,606 | **120** |
| **Uninfected** | 38 | 2,748 |

Final validation accuracy was 0.9665 (val_loss 0.1445), with no meaningful train/val gap —
the model is not overfitting.

**The number that matters most is recall on Parasitized: 0.9560.** 120 infected cells were
called clean. In a screening context false negatives are far more costly than false positives,
and this model's errors skew the wrong way. Shifting the decision threshold away from 0.5
would trade some precision for sensitivity, and is worth doing before this is useful for
anything.

![Training loss and accuracy](training_plot.png)

## Intended use and limitations

Worth being blunt about what this can and cannot do, because "malaria diagnosis" oversells it.

**What the model actually consumes** is a 64×64 crop of a *single* red blood cell. Producing
one of those in the real world means: draw blood → make a thin smear → methanol-fix →
Giemsa-stain (correct stain, buffered water near pH 7.2, correct timing) → view at 100×
under oil immersion → capture an image → **segment it into individual cells**. This model
does only the very last step. Clinical diagnosis also requires *quantifying* parasites per
microlitre across many fields, which this does not do.

**So this is not a point-of-care tool for low-resource settings.** Anyone equipped to do the
staining and microscopy above is generally a trained microscopist who can read the slide
directly. The microscope, stain, power and trained hand are the binding constraints — not
the classification. At community level the established answer is a **rapid diagnostic test**
(lateral-flow, antigen-based, no electricity, ~15–20 min, well under a dollar).

**Where automated microscopy genuinely helps** is at district-hospital and reference-lab
level, doing what RDTs cannot: quantifying parasitaemia for severe-case management,
identifying species (which changes treatment), monitoring parasite clearance after treatment
(RDT antigen persists for weeks), and easing the shortage of expert microscopists. Deployed
systems in this space pair the model with motorised, autofocusing slide hardware — the
classifier is the cheap part.

**Dataset limitations:**

- **Single species.** The dataset is *P. falciparum* only, so the model cannot speciate.
- **Single site.** Slides come from one hospital in Bangladesh. Staining protocol, optics
  and camera all differ between labs, and the model is unlikely to generalise unchanged.
- **Balanced by construction** (~50/50), unlike real prevalence, so accuracy here is
  optimistic relative to a screening population.

## Setup

Requires Python 3.13+ and roughly 700 MB of disk for the dataset and its copies.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install tensorflow scikit-learn matplotlib imutils numpy
```

Download `cell_images.zip` from the
[NIH dataset page](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#malaria-datasets)
and extract so that the layout is:

```
malaria/cell_images/Parasitized/
malaria/cell_images/Uninfected/
```

## Usage

**1. Build the splits.** Copies the 27,558 images into 80/10/20 train/validation/test
directories. Seeded with `random.seed(42)`, so the split is reproducible across machines.

```bash
python build_dataset.py
```

Produces 19,842 training / 2,204 validation / 5,512 testing images.

**2. Train.**

```bash
python train_model.py
```

Optional `--model` and `--plot` override the output paths from `pyimagesearch/config.py`.
The script checkpoints the best-val_loss weights every epoch, logs per-epoch metrics to
`training_log.csv`, then reloads the best checkpoint, prints the test-set classification
report, and writes the training curve.

### A note on training time

TensorFlow ≥ 2.11 has **no GPU support on native Windows**. On CPU this run takes roughly
50 min/epoch — about **41 hours** for 50 epochs. Measured on this project, not extrapolated
from the tutorial.

Practical options: run it on a Colab/Kaggle GPU (~1 hour), use WSL2 with CUDA, or cut the
epoch count. Because training checkpoints on every improvement, an interrupted run still
leaves a usable model behind.

## Model

A small ResNet (~2.16 M parameters) built from scratch in `pyimagesearch/resnet.py`:

- Pre-activation residual modules with bottleneck (1×1 → 3×3 → 1×1) blocks
- Stages `(3, 4, 6)` with filters `(64, 128, 256, 512)`
- 64×64×3 input, 2-way softmax output
- SGD, initial LR 0.1, momentum 0.9, polynomial decay to 0 over 50 epochs
- Batch size 32, L2 regularisation 5e-4
- Augmentation: rotation 20°, zoom/shift/shear 0.05, horizontal flip

## Project structure

```
build_dataset.py           split raw images into train/validation/test
train_model.py             train, evaluate, checkpoint, plot
pyimagesearch/
    config.py              paths and split ratios
    resnet.py              ResNet architecture
malaria/cell_images/       raw dataset (gitignored)
training/ validation/ testing/   generated splits (gitignored)
```

The trained model (`malaria_resnet_model.keras`) and the epoch log (`training_log.csv`) are
gitignored; rerun `train_model.py` to regenerate them. `training_plot.png` is tracked so the
chart above renders.

## Possible next steps

- Tune the decision threshold for sensitivity rather than accuracy
- Report ROC-AUC and a precision–recall curve, which suit a screening task better than accuracy
- Inspect the 120 false negatives — low parasitaemia? early ring stages? staining artifacts?
- Test generalisation against a second dataset from a different lab
- Add the segmentation step, so the input can be a whole field of view rather than one cell

## License and data

Code follows the PyImageSearch tutorial. The dataset is provided by the U.S. National Library
of Medicine (LHNCBC) and is in the public domain.
