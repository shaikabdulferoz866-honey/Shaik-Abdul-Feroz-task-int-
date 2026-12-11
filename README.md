# Handwritten Digit Recognition

A reproducible 10-class handwritten digit recognition project using real optical digit images, SVM and a multilayer perceptron (MLP). This follows the classical-ML-baseline option of the internship brief, rather than training an MNIST CNN.

## Dataset

[UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), as distributed by [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). The bundled data is a copy of the original UCI test subset. We create our own stratified split within that subset; this is not the official full UCI benchmark or MNIST. 1,797 real grayscale 8×8 digit images, 64 features (0–16), labels 0–9. No download required; `data/digits.csv` is a generated copy of the built-in data.

## Setup and execution

Run commands from the project directory. Use Python 3.11 or 3.12 with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python train.py
python predict.py --image data/sample_digit.png
python -m unittest discover -s tests -v
jupyter notebook
```

Open `handwritten_digit_recognition.ipynb` and Run All. Training can be performed from either script or notebook. For a custom, tightly cropped single dark digit on white paper, use `python predict.py --image your_digit.png --dark-ink`. The classifier requires an 8×8 representation; arbitrary photos are not validated. Do not load untrusted joblib files. Retrain if your installed scikit-learn version differs.

## Methodology

1. Validate required columns, numeric finite pixel ranges and digit labels; remove repeated pixel vectors and conflicting labels before splitting.
2. Flag unusual total ink using 1.5×IQR; retain plausible handwriting variation.
3. Stratified 80/20 train/test split, seed 42. Normalize pixels by dividing by 16 within each pipeline.
4. Compare majority baseline, RBF SVM (C=10), and MLP (64,32 hidden neurons, early stopping) using five-fold training-only cross-validation.
5. Select by macro F1, refit on training data and evaluate the independent held-out test split. Save selected model, predictions, charts and reports.

## Measured results

| Metric | Result |
|---|---:|
| Cleaned samples | 1797 |
| Invalid / duplicate / conflicting removed | 0 / 0 / 0 |
| Ink outliers retained | 4 |
| Training / testing | 1437 / 360 |
| Selected model | SVM (RBF) |
| CV macro F1 | 0.9882 |
| Test accuracy | 99.44% |
| Test macro F1 | 0.9944 |
| Correct predictions | 358/360 |

Five-fold macro F1: SVM 0.9882, MLP 0.9427, dummy baseline 0.0183. All 11 unit tests passed; notebook execution and sample image inference verified. These are actual dataset results, not synthetic scores. The split is sample-level because writer identifiers are not available; external handwriting performance is unknown.

## Output screenshots

![Predictions](outputs/06_prediction_examples.png)

![Confusion matrix](outputs/04_confusion_matrix.png)

Seven charts, detailed CSV metrics, the trained model and the [insights report](outputs/insights.md) are included. The error gallery shows the two held-out mistakes.

## Project files

- `pipeline.py`: validation and preprocessing
- `train.py`: training, cross-validation, evaluation and outputs
- `predict.py`: reusable local image inference
- `handwritten_digit_recognition.ipynb`: executed training notebook
- `data/`: dataset and held-out sample image
- `outputs/`: model, metrics, seven plots and logs
- `tests/`: automated tests

## References

- [UCI dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
- [scikit-learn digit recognition example](https://scikit-learn.org/stable/auto_examples/classification/plot_digits_classification.html)
- [SVM guide](https://scikit-learn.org/stable/modules/svm.html)
- [Neural networks guide](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
- [Evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [GitHub basics](https://docs.github.com/en/get-started/start-your-journey/hello-world)

## Submission

Create a public repository named `handwritten-digit-recognition`, commit this project and push to GitHub. Repository URL: pending publication.
