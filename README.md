from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Eight synthetic daily study-hour values and paired quiz marks.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def safe_correlation(a, b):
    """Return Pearson correlation; NaN is returned if either vector is constant."""
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def print_statistics(label, values):
    print(f"\n{label}: {values.tolist()}")
    print(f"Mean: {np.mean(values):.4f}")
    print(f"Median: {np.median(values):.4f}")
    print(f"Population variance (ddof=0): {np.var(values, ddof=0):.4f}")
    print(f"Sample variance (ddof=1): {np.var(values, ddof=1):.4f}")
    print(f"Population standard deviation: {np.std(values, ddof=0):.4f}")

def gradient_descent(x, y, learning_rate, iterations=1000):
    # Standardize x so both learning rates can be compared stably.
    x_scaled = (x - np.mean(x)) / np.std(x)
    weight = 0.0
    bias = float(np.mean(y))
    losses = []

    for _ in range(iterations):
        error = (weight * x_scaled + bias) - y
        losses.append(float(np.mean(error ** 2)))
        dw = 2 * np.mean(error * x_scaled)
        db = 2 * np.mean(error)
        weight -= learning_rate * dw
        bias -= learning_rate * db

    final_error = (weight * x_scaled + bias) - y
    losses.append(float(np.mean(final_error ** 2)))
    return weight, bias, np.array(losses)

def main():
    print("WEEK 02 - INDEPENDENT PRACTICAL TASK")
    print("Data provenance: self-created synthetic sample values from the assignment clarification.")
    print_statistics("Study hours", study_hours)

    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    print(f"\nDot product [1, 2, 3] · [4, 5, 6]: {np.dot(vector_a, vector_b):.4f}")

    covariance = np.cov(study_hours, quiz_marks, ddof=1)[0, 1]
    correlation = safe_correlation(study_hours, quiz_marks)
    print(f"Sample covariance (study hours, quiz marks): {covariance:.4f}")
    print(f"Pearson correlation: {correlation:.4f}")
    print("Interpretation: positive correlation means the two variables move together in this sample; it does not establish cause and effect.")

    loss_curves = {}
    for rate in (0.01, 0.1):
        weight, bias, losses = gradient_descent(study_hours, quiz_marks, rate)
        loss_curves[rate] = losses
        print(f"\nLearning rate {rate}:")
        print(f"  MSE after 10 iterations: {losses[10]:.4f}")
        print(f"  MSE after 100 iterations: {losses[100]:.4f}")
        print(f"  Final MSE after 1000 iterations: {losses[-1]:.4f}")

    plt.figure(figsize=(8, 5))
    for rate, losses in loss_curves.items():
        plt.plot(losses, label=f"Learning rate = {rate}")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "loss_vs_iteration.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()
    print(f"\nLoss plot saved to: {plot_path}")

    # Outlier test: change the last study-hours value from 5.0 to 25.0.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    print_statistics("Study hours after replacing 5.0 with 25.0", outlier_hours)
    print(f"Original mean = {np.mean(study_hours):.4f}; outlier mean = {np.mean(outlier_hours):.4f}")
    print(f"Original median = {np.median(study_hours):.4f}; outlier median = {np.median(outlier_hours):.4f}")
    print("Observation: the outlier increases the mean and variance, while the median is less affected.")

    # Boundary test: a constant vector has zero standard deviation.
    constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    print("\nConstant-vector boundary test:")
    print("Vector:", constant.tolist())
    print(f"Standard deviation: {np.std(constant):.4f}")
    print("Correlation with quiz marks:", safe_correlation(constant, quiz_marks))
    print("Expected handling: correlation is undefined (NaN) when a vector has zero standard deviation.")

if __name__ == "__main__":
    main()
