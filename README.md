# Iris Pattern Recognition System

This project implements a complete Python-based statistical pattern recognition system using the Iris dataset. It does not use ready-made classifiers such as Gaussian Naive Bayes, SVM, KNN, Decision Tree, or any other pre-built classification model.

The core classification logic is implemented manually using:

- class prior probabilities
- mean vectors
- variance vectors
- covariance matrices
- multivariate Gaussian density estimation
- joint probabilities
- posterior probabilities
- Bayesian discriminant functions
- minimum-error-rate classification
- manually computed accuracy and confusion matrix

## Dataset

The system reads:

```bash
archive (2)/Iris.csv
```

For clear 2D visualization and decision-surface plotting, the classifier uses:

- `PetalLengthCm`
- `PetalWidthCm`

These two features separate the Iris classes well while still allowing a readable 2D decision boundary.

## Run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run with the default unknown pattern:

```bash
python3 pattern_recognition_system.py
```

Run with a custom unknown pattern:

```bash
python3 pattern_recognition_system.py --sample 4.8 1.8
```

Select an existing Iris row as the unknown pattern:

```bash
python3 pattern_recognition_system.py --select-row 101
```

## Outputs

The program prints the numerical analysis in the terminal and saves a copy to:

```bash
outputs/numerical_report.txt
```

Graphical outputs are saved in:

```bash
outputs/
```

Generated figures include:

- `input_patterns.png`
- `class_distribution.png`
- `gaussian_density_contours.png`
- `decision_surface.png`
- `decision_surface_unknown.png`
- `confusion_matrix.png`
- `learning_adaptation.png`
- `decision_surface_adapted.png`

## Complete Pipeline

The final system demonstrates:

Input Data -> Feature Representation -> Learning -> Probability Estimation -> Gaussian Model -> Discriminant Function -> Classification -> Decision Surface -> Performance Evaluation
