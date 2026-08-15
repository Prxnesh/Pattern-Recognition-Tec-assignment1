from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "archive (2)" / "Iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURE_COLUMNS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
DEFAULT_FEATURES = ("PetalLengthCm", "PetalWidthCm")

CLASS_COLORS = {
    "Iris-setosa": "#0f766e",
    "Iris-versicolor": "#b45309",
    "Iris-virginica": "#2563eb",
}
SURFACE_COLORS = ["#d1fae5", "#ffedd5", "#dbeafe"]


@dataclass
class IrisDataset:
    ids: np.ndarray
    feature_names: list[str]
    X: np.ndarray
    y: np.ndarray


@dataclass
class ClassStatistics:
    label: str
    prior: float
    mean: np.ndarray
    variance: np.ndarray
    covariance: np.ndarray


class GaussianPatternClassifier:
    """Minimum-error-rate classifier using class-conditional Gaussian densities."""

    def __init__(self, regularization: float = 1e-6) -> None:
        self.regularization = regularization
        self.statistics_: list[ClassStatistics] = []
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianPatternClassifier":
        classes, counts = np.unique(y, return_counts=True)
        self.classes_ = classes
        self.statistics_ = []

        for label, count in zip(classes, counts):
            samples = X[y == label]
            mean = samples.mean(axis=0)
            variance = samples.var(axis=0, ddof=1)
            covariance = np.cov(samples, rowvar=False, ddof=1)
            if covariance.ndim == 0:
                covariance = np.array([[float(covariance)]])
            covariance = covariance + self.regularization * np.eye(X.shape[1])
            prior = float(count / len(y))
            self.statistics_.append(ClassStatistics(str(label), prior, mean, variance, covariance))

        return self

    def _log_gaussian_density(self, x: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
        dimension = x.shape[0]
        diff = x - mean
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            covariance = covariance + self.regularization * np.eye(covariance.shape[0])
            sign, logdet = np.linalg.slogdet(covariance)
        precision_diff = np.linalg.solve(covariance, diff)
        mahalanobis_distance = float(diff.T @ precision_diff)
        normalizer = dimension * math.log(2.0 * math.pi) + logdet
        return -0.5 * (normalizer + mahalanobis_distance)

    def likelihoods(self, X: np.ndarray) -> np.ndarray:
        likelihood_rows = []
        for x in X:
            row = [
                math.exp(self._log_gaussian_density(x, stats.mean, stats.covariance))
                for stats in self.statistics_
            ]
            likelihood_rows.append(row)
        return np.array(likelihood_rows)

    def discriminant_scores(self, X: np.ndarray) -> np.ndarray:
        log_likelihoods = np.log(np.maximum(self.likelihoods(X), np.finfo(float).tiny))
        log_priors = np.log(np.array([stats.prior for stats in self.statistics_]))
        return log_likelihoods + log_priors

    def joint_probabilities(self, X: np.ndarray) -> np.ndarray:
        priors = np.array([stats.prior for stats in self.statistics_])
        return self.likelihoods(X) * priors

    def posterior_probabilities(self, X: np.ndarray) -> np.ndarray:
        joint = self.joint_probabilities(X)
        evidence = joint.sum(axis=1, keepdims=True)
        return joint / evidence

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.discriminant_scores(X)
        best_indices = np.argmax(scores, axis=1)
        return np.array([self.statistics_[index].label for index in best_indices])

    def class_statistics(self) -> list[ClassStatistics]:
        return self.statistics_


def load_iris_dataset(path: Path = DATASET_PATH, features: tuple[str, str] = DEFAULT_FEATURES) -> IrisDataset:
    if not path.exists():
        raise FileNotFoundError(f"Iris dataset not found at {path}")

    invalid_features = [feature for feature in features if feature not in FEATURE_COLUMNS]
    if invalid_features:
        raise ValueError(f"Unknown feature column(s): {', '.join(invalid_features)}")

    ids: list[int] = []
    X: list[list[float]] = []
    y: list[str] = []

    with path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            ids.append(int(row["Id"]))
            X.append([float(row[feature]) for feature in features])
            y.append(row["Species"])

    return IrisDataset(np.array(ids), list(features), np.array(X, dtype=float), np.array(y))


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.3,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        shuffled = rng.permutation(indices)
        test_count = int(round(len(indices) * test_ratio))
        test_indices.extend(shuffled[:test_count])
        train_indices.extend(shuffled[test_count:])

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: Iterable[str]) -> np.ndarray:
    class_list = list(classes)
    class_to_index = {label: index for index, label in enumerate(class_list)}
    matrix = np.zeros((len(class_list), len(class_list)), dtype=int)

    for true_label, predicted_label in zip(y_true, y_pred):
        matrix[class_to_index[str(true_label)], class_to_index[str(predicted_label)]] += 1

    return matrix


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    ensure_output_dir()
    path = OUTPUT_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def plot_input_patterns(dataset: IrisDataset, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))

    for label in np.unique(dataset.y):
        samples = dataset.X[dataset.y == label]
        ax.scatter(
            samples[:, 0],
            samples[:, 1],
            s=34,
            alpha=0.82,
            color=CLASS_COLORS[str(label)],
            label=str(label).replace("Iris-", ""),
        )

    ax.set_title("Iris Input Patterns")
    ax.set_xlabel(dataset.feature_names[0])
    ax.set_ylabel(dataset.feature_names[1])
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    return save_figure(fig, filename)


def plot_class_distribution(y: np.ndarray, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    classes, counts = np.unique(y, return_counts=True)
    colors = [CLASS_COLORS[str(label)] for label in classes]
    ax.bar([str(label).replace("Iris-", "") for label in classes], counts, color=colors)
    ax.set_title("Iris Class Distribution")
    ax.set_ylabel("Number of patterns")
    ax.grid(axis="y", alpha=0.2)
    return save_figure(fig, filename)


def grid_for(X: np.ndarray, padding: float = 0.5, points: int = 320) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min, x_max = X[:, 0].min() - padding, X[:, 0].max() + padding
    y_min, y_max = X[:, 1].min() - padding, X[:, 1].max() + padding
    grid_x, grid_y = np.meshgrid(np.linspace(x_min, x_max, points), np.linspace(y_min, y_max, points))
    grid = np.c_[grid_x.ravel(), grid_y.ravel()]
    return grid_x, grid_y, grid


def plot_gaussian_density_contours(
    classifier: GaussianPatternClassifier,
    dataset: IrisDataset,
    filename: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    grid_x, grid_y, grid = grid_for(dataset.X)

    for stats in classifier.class_statistics():
        probabilities = np.array(
            [math.exp(classifier._log_gaussian_density(point, stats.mean, stats.covariance)) for point in grid]
        )
        contour = probabilities.reshape(grid_x.shape)
        ax.contour(
            grid_x,
            grid_y,
            contour,
            levels=7,
            colors=CLASS_COLORS[stats.label],
            alpha=0.68,
        )

    for label in np.unique(dataset.y):
        samples = dataset.X[dataset.y == label]
        ax.scatter(samples[:, 0], samples[:, 1], s=18, alpha=0.55, color=CLASS_COLORS[str(label)])

    ax.set_title("Gaussian Density Estimation by Class")
    ax.set_xlabel(dataset.feature_names[0])
    ax.set_ylabel(dataset.feature_names[1])
    ax.grid(alpha=0.15)
    return save_figure(fig, filename)


def plot_decision_surface(
    classifier: GaussianPatternClassifier,
    dataset: IrisDataset,
    filename: str,
    title: str,
    unknown_sample: np.ndarray | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    classes = [stats.label for stats in classifier.class_statistics()]
    class_to_int = {label: index for index, label in enumerate(classes)}
    grid_x, grid_y, grid = grid_for(dataset.X)
    predicted_labels = classifier.predict(grid)
    numeric_predictions = np.array([class_to_int[str(label)] for label in predicted_labels]).reshape(grid_x.shape)

    ax.contourf(
        grid_x,
        grid_y,
        numeric_predictions,
        levels=np.arange(-0.5, len(classes) + 0.5, 1),
        colors=SURFACE_COLORS[: len(classes)],
        alpha=0.66,
    )

    for label in np.unique(dataset.y):
        samples = dataset.X[dataset.y == label]
        ax.scatter(
            samples[:, 0],
            samples[:, 1],
            s=24,
            color=CLASS_COLORS[str(label)],
            edgecolor="white",
            linewidth=0.35,
            label=str(label).replace("Iris-", ""),
        )

    if unknown_sample is not None:
        ax.scatter(
            unknown_sample[0],
            unknown_sample[1],
            marker="*",
            s=260,
            color="#111827",
            edgecolor="white",
            linewidth=0.8,
            label="Unknown pattern",
            zorder=5,
        )

    ax.set_title(title)
    ax.set_xlabel(dataset.feature_names[0])
    ax.set_ylabel(dataset.feature_names[1])
    ax.legend(loc="best")
    ax.grid(alpha=0.15)
    return save_figure(fig, filename)


def plot_confusion_matrix(matrix: np.ndarray, classes: Iterable[str], filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.1))
    class_names = [str(label).replace("Iris-", "") for label in classes]
    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(class_names)), class_names, rotation=25, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion Matrix")

    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return save_figure(fig, filename)


def plot_learning_adaptation(
    before: GaussianPatternClassifier,
    after: GaussianPatternClassifier,
    before_dataset: IrisDataset,
    after_dataset: IrisDataset,
    filename: str,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    classes = [stats.label for stats in before.class_statistics()]
    class_to_int = {label: index for index, label in enumerate(classes)}
    grid_x, grid_y, grid = grid_for(after_dataset.X, points=300)

    panels = [
        (axes[0], before, before_dataset, "Before adding new patterns"),
        (axes[1], after, after_dataset, "After adding new patterns"),
    ]

    for axis, model, dataset, title in panels:
        predicted_labels = model.predict(grid)
        numeric_predictions = np.array([class_to_int[str(label)] for label in predicted_labels]).reshape(grid_x.shape)
        axis.contourf(
            grid_x,
            grid_y,
            numeric_predictions,
            levels=np.arange(-0.5, len(classes) + 0.5, 1),
            colors=SURFACE_COLORS[: len(classes)],
            alpha=0.66,
        )

        for label in np.unique(dataset.y):
            samples = dataset.X[dataset.y == label]
            axis.scatter(
                samples[:, 0],
                samples[:, 1],
                s=20,
                color=CLASS_COLORS[str(label)],
                edgecolor="white",
                linewidth=0.3,
            )

        axis.set_title(title)
        axis.set_xlabel(dataset.feature_names[0])
        axis.grid(alpha=0.15)

    axes[0].set_ylabel(before_dataset.feature_names[1])
    return save_figure(fig, filename)


def classify_unknown_pattern(classifier: GaussianPatternClassifier, sample: np.ndarray) -> list[str]:
    sample_2d = sample.reshape(1, -1)
    likelihoods = classifier.likelihoods(sample_2d)[0]
    joint = classifier.joint_probabilities(sample_2d)[0]
    posteriors = classifier.posterior_probabilities(sample_2d)[0]
    discriminants = classifier.discriminant_scores(sample_2d)[0]
    prediction = classifier.predict(sample_2d)[0]

    lines = [
        "",
        "Unknown pattern analysis",
        f"  Input pattern: {np.array2string(sample, precision=4)}",
    ]

    for index, stats in enumerate(classifier.class_statistics()):
        compact_label = stats.label.replace("Iris-", "")
        lines.extend(
            [
                f"  {stats.label}:",
                f"    Prior P({compact_label}) = {stats.prior:.6f}",
                f"    Conditional probability density p(x|{compact_label}) = {likelihoods[index]:.10f}",
                f"    Joint probability p(x,{compact_label}) = {joint[index]:.10f}",
                f"    Posterior probability P({compact_label}|x) = {posteriors[index]:.10f}",
                f"    Discriminant g_{compact_label}(x) = {discriminants[index]:.10f}",
            ]
        )

    lines.append(f"  Predicted class by minimum-error-rate rule: {prediction}")
    return lines


def prompt_for_sample(default_sample: np.ndarray, feature_names: list[str]) -> np.ndarray:
    if not sys.stdin.isatty():
        return default_sample

    prompt = (
        f"Enter an unknown pattern as '{feature_names[0]} {feature_names[1]}' "
        f"or press Enter for {default_sample.tolist()}: "
    )
    response = input(prompt).strip()
    if not response:
        return default_sample

    parts = response.replace(",", " ").split()
    if len(parts) != 2:
        print("Invalid input, using the default sample.")
        return default_sample

    try:
        return np.array([float(parts[0]), float(parts[1])], dtype=float)
    except ValueError:
        print("Invalid numeric input, using the default sample.")
        return default_sample


def selected_row_sample(dataset: IrisDataset, row_id: int) -> np.ndarray:
    matches = np.flatnonzero(dataset.ids == row_id)
    if len(matches) == 0:
        raise ValueError(f"No Iris row found with Id={row_id}")
    return dataset.X[matches[0]]


def print_model_summary(classifier: GaussianPatternClassifier, feature_names: list[str]) -> list[str]:
    lines = ["", "Probability and statistical analysis", f"  Features used: {', '.join(feature_names)}"]

    for stats in classifier.class_statistics():
        lines.extend(
            [
                f"",
                f"Class: {stats.label}",
                f"  Prior probability: {stats.prior:.6f}",
                f"  Mean vector: {np.array2string(stats.mean, precision=5)}",
                f"  Variance vector: {np.array2string(stats.variance, precision=5)}",
                f"  Covariance matrix:",
                f"{np.array2string(stats.covariance, precision=5)}",
            ]
        )

    return lines


def evaluation_lines(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> list[str]:
    matrix = confusion_matrix(y_true, y_pred, classes)
    return [
        "",
        "Performance evaluation",
        f"  Accuracy: {accuracy(y_true, y_pred):.4f}",
        "  Confusion matrix rows=actual, columns=predicted:",
        np.array2string(matrix),
    ]


def build_adapted_training_data(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    extra_patterns = np.array(
        [
            [4.9, 1.8],
            [5.0, 1.7],
            [5.1, 1.8],
            [5.3, 1.9],
            [5.4, 2.0],
            [5.6, 2.1],
        ],
        dtype=float,
    )
    extra_labels = np.array(["Iris-virginica"] * len(extra_patterns))
    return np.vstack([X_train, extra_patterns]), np.concatenate([y_train, extra_labels])


def write_report(lines: list[str], figure_paths: list[Path]) -> Path:
    ensure_output_dir()
    report_path = OUTPUT_DIR / "numerical_report.txt"
    report_lines = [
        "Iris Statistical Pattern Recognition System",
        "Pipeline: Input Data -> Feature Representation -> Learning -> Probability Estimation -> "
        "Gaussian Model -> Discriminant Function -> Classification -> Decision Surface -> Performance Evaluation",
        "",
        *lines,
        "",
        "Generated graphical outputs:",
        *[f"  {path}" for path in figure_paths],
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iris statistical pattern recognition system using a manually implemented Gaussian classifier."
    )
    parser.add_argument(
        "--sample",
        nargs=2,
        type=float,
        metavar=("PETAL_LENGTH", "PETAL_WIDTH"),
        help="Unknown pattern to classify using the selected Iris features.",
    )
    parser.add_argument(
        "--select-row",
        type=int,
        metavar="IRIS_ID",
        help="Use an existing Iris.csv row Id as the unknown pattern.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_iris_dataset()
    X_train, X_test, y_train, y_test = stratified_train_test_split(dataset.X, dataset.y)
    train_dataset = IrisDataset(dataset.ids[: len(X_train)], dataset.feature_names, X_train, y_train)

    classifier = GaussianPatternClassifier().fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    classes = np.unique(dataset.y)
    matrix = confusion_matrix(y_test, y_pred, classes)

    if args.sample is not None:
        unknown_sample = np.array(args.sample, dtype=float)
    elif args.select_row is not None:
        unknown_sample = selected_row_sample(dataset, args.select_row)
    else:
        unknown_sample = prompt_for_sample(np.array([4.8, 1.8], dtype=float), dataset.feature_names)

    figure_paths = [
        plot_input_patterns(dataset, "input_patterns.png"),
        plot_class_distribution(dataset.y, "class_distribution.png"),
        plot_gaussian_density_contours(classifier, train_dataset, "gaussian_density_contours.png"),
        plot_decision_surface(classifier, dataset, "decision_surface.png", "Iris Decision Surface"),
        plot_decision_surface(
            classifier,
            dataset,
            "decision_surface_unknown.png",
            "Iris Decision Surface with Unknown Pattern",
            unknown_sample=unknown_sample,
        ),
        plot_confusion_matrix(matrix, classes, "confusion_matrix.png"),
    ]

    X_adapted, y_adapted = build_adapted_training_data(X_train, y_train)
    adapted_dataset = IrisDataset(np.arange(1, len(X_adapted) + 1), dataset.feature_names, X_adapted, y_adapted)
    adapted_classifier = GaussianPatternClassifier().fit(X_adapted, y_adapted)
    figure_paths.extend(
        [
            plot_learning_adaptation(
                classifier,
                adapted_classifier,
                train_dataset,
                adapted_dataset,
                "learning_adaptation.png",
            ),
            plot_decision_surface(
                adapted_classifier,
                adapted_dataset,
                "decision_surface_adapted.png",
                "Decision Surface After Learning Adaptation",
            ),
        ]
    )

    lines: list[str] = []
    lines.extend(print_model_summary(classifier, dataset.feature_names))
    lines.extend(classify_unknown_pattern(classifier, unknown_sample))
    lines.extend(evaluation_lines(y_test, y_pred, classes))
    lines.extend(
        [
            "",
            "Learning and adaptation",
            "  Added 6 Iris-virginica-like patterns near the versicolor/virginica boundary.",
            "  Re-estimated priors, means, variances, covariances, and decision surfaces after adding data.",
            "  Compare outputs/learning_adaptation.png and outputs/decision_surface_adapted.png.",
        ]
    )

    for line in lines:
        print(line)

    report_path = write_report(lines, figure_paths)
    print("\nSaved numerical report:")
    print(f"  {report_path}")
    print("\nSaved graphical outputs:")
    for path in figure_paths:
        print(f"  {path}")

    if sys.stdin.isatty():
        plt.show()


if __name__ == "__main__":
    main()
