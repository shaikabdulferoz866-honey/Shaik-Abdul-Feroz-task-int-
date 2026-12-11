# Results and insights

- 1797 valid digit images remained after validation; 0 repeated pixel vectors were removed.
- 4 unusual ink totals were flagged and retained because writing variation is legitimate.
- SVM (RBF) had the highest five-fold training macro F1 (0.9882).
- Held-out accuracy was 99.44%, with macro F1 0.9944.
- 358 of 360 test images were correctly classified.
- Inspect the confusion matrix and error gallery to understand ambiguous handwriting.
- Results are limited to the 8x8 UCI-derived dataset; writer identifiers are unavailable, and custom photos have not been independently evaluated.
