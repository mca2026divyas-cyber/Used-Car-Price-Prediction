
"""Used Car Price Prediction: Linear Regression from scratch with NumPy."""

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "used_cars_sample.csv"
OUT = ROOT / "outputs"

FEATURES = ["age", "km_driven", "engine"]
TARGET = "selling_price"

LEARNING_RATE = 0.03
EPOCHS = 3000
TEST_FRACTION = 0.2
RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD AND CLEAN DATA
# --------------------------------------------------

def load_data(path=DATA_PATH):
    """Load, clean and validate the dataset."""

    df = pd.read_csv(path)

    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    df = df[
        (df[FEATURES] >= 0).all(axis=1)
        & (df[TARGET] > 0)
    ]

    if len(df) < 5:
        raise ValueError("At least five valid records are required.")

    return df.reset_index(drop=True)


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

def train_test_split_manual(
    X, y, test_fraction=TEST_FRACTION, seed=RANDOM_SEED
):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    n_test = max(1, int(round(len(X) * test_fraction)))

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx]
    )


# --------------------------------------------------
# 4. FEATURE STANDARDIZATION
# --------------------------------------------------

def standardize_train_test(X_train, X_test):

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std


def add_bias(X):
    """Add intercept column."""
    return np.column_stack([np.ones(len(X)), X])


# --------------------------------------------------
# 5. EVALUATION METRICS
# --------------------------------------------------

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred):

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")


# --------------------------------------------------
# 6. NORMAL EQUATION
# --------------------------------------------------

def normal_equation(X, y):
    return np.linalg.pinv(X) @ y


# --------------------------------------------------
# 7. GRADIENT DESCENT
# --------------------------------------------------

def gradient_descent(X, y, learning_rate=LEARNING_RATE, epochs=EPOCHS):

    m, n = X.shape

    weights = np.zeros(n)
    losses = []

    for _ in range(epochs):

        predictions = X @ weights
        errors = predictions - y

        gradient = (2 / m) * (X.T @ errors)

        weights -= learning_rate * gradient

        losses.append(mse(y, X @ weights))

    return weights, losses


# --------------------------------------------------
# 8. GRAPH GENERATION
# --------------------------------------------------

def save_plots(y_test, pred, losses, residuals):

    OUT.mkdir(exist_ok=True)

    # Actual vs Predicted

    plt.figure(figsize=(7, 5))

    plt.scatter(y_test, pred, alpha=0.75)

    low = min(y_test.min(), pred.min())
    high = max(y_test.max(), pred.max())

    plt.plot([low, high], [low, high], linestyle="--")

    plt.xlabel("Actual selling price (Rs. lakh)")
    plt.ylabel("Predicted selling price (Rs. lakh)")
    plt.title("Actual vs Predicted Used Car Price")

    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Gradient Descent Loss Curve

    plt.figure(figsize=(7, 5))

    plt.plot(range(1, len(losses) + 1), losses)

    plt.xlabel("Epoch")
    plt.ylabel("Training MSE")
    plt.title("Gradient Descent Loss Curve")

    plt.tight_layout()
    plt.savefig(OUT / "loss_curve.png", dpi=150)
    plt.close()

    # Residual Plot

    plt.figure(figsize=(7, 5))

    plt.scatter(pred, residuals, alpha=0.75)
    plt.axhline(0, linestyle="--")

    plt.xlabel("Predicted selling price (Rs. lakh)")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("Residual Plot")

    plt.tight_layout()
    plt.savefig(OUT / "residual_plot.png", dpi=150)
    plt.close()


# --------------------------------------------------
# 9. REGRESSION LINE GRAPH
# --------------------------------------------------

def save_regression_plots(X_raw, y, x_mean, x_std, weights):

    plt.figure(figsize=(7, 5))

    # Actual data points: Age vs Selling Price
    plt.scatter(
        X_raw[:, 0],
        y,
        alpha=0.65,
        label="Actual data"
    )

    # Generate age values for the fitted line
    age_range = np.linspace(
        X_raw[:, 0].min(),
        X_raw[:, 0].max(),
        100
    )

    # Hold kilometres and engine at training means
    line_features = np.column_stack([
        age_range,
        np.full(100, x_mean[1]),
        np.full(100, x_mean[2])
    ])

    # Apply the same training standardization
    line_scaled = (line_features - x_mean) / x_std

    # Predict selling prices
    line_predictions = add_bias(line_scaled) @ weights

    plt.plot(
        age_range,
        line_predictions,
        linestyle="--",
        linewidth=2,
        label="Fitted regression line"
    )

    plt.xlabel("Car age (years)")
    plt.ylabel("Selling price (Rs. lakh)")
    plt.title("Age vs Selling Price with Fitted Regression Line")
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUT / "regression_line.png", dpi=150)
    plt.close()


# --------------------------------------------------
# 10. RESIDUAL NORMALITY CHECK
# --------------------------------------------------

def check_residual_normality(residuals):

    residuals = np.asarray(residuals, dtype=float)

    n = len(residuals)

    if n < 3:
        print("Not enough residuals for normality analysis.")
        return

    mean_res = np.mean(residuals)
    std_res = np.std(residuals, ddof=1)

    if std_res == 0:
        print("Residuals are constant; normality test is not informative.")
        return

    centered = residuals - mean_res

    m2 = np.mean(centered ** 2)
    m3 = np.mean(centered ** 3)
    m4 = np.mean(centered ** 4)

    skewness = m3 / (m2 ** 1.5)
    kurtosis = m4 / (m2 ** 2)

    # Jarque-Bera statistic
    jb = (n / 6) * (
        skewness ** 2 + ((kurtosis - 3) ** 2) / 4
    )

    # Approximate p-value for chi-square distribution with 2 df
    p_value = np.exp(-jb / 2)

    print("\nRESIDUAL NORMALITY CHECK")
    print(f"Residual mean: {mean_res:.6f}")
    print(f"Residual standard deviation: {std_res:.6f}")
    print(f"Skewness: {skewness:.6f}")
    print(f"Kurtosis: {kurtosis:.6f}")
    print(f"Jarque-Bera statistic: {jb:.6f}")
    print(f"Approximate p-value: {p_value:.6f}")

    if p_value > 0.05:
        print("Result: No significant evidence against normality.")
    else:
        print("Result: Evidence suggests residuals may not be normally distributed.")

    # Residual histogram with fitted normal curve

    plt.figure(figsize=(7, 5))

    plt.hist(
        residuals,
        bins=10,
        density=True,
        alpha=0.65,
        edgecolor="black",
        label="Residuals"
    )

    x_values = np.linspace(
        residuals.min() - std_res,
        residuals.max() + std_res,
        200
    )

    normal_curve = (
        1 / (std_res * np.sqrt(2 * np.pi))
    ) * np.exp(
        -0.5 * ((x_values - mean_res) / std_res) ** 2
    )

    plt.plot(
        x_values,
        normal_curve,
        linestyle="--",
        linewidth=2,
        label="Normal distribution"
    )

    plt.xlabel("Residual value")
    plt.ylabel("Density")
    plt.title("Residual Normality: Histogram")
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUT / "residual_normality.png", dpi=150)
    plt.close()

    # Normal Q-Q Plot using Python standard library

    sorted_residuals = np.sort(residuals)

    theoretical_quantiles = np.array([
        NormalDist().inv_cdf((i - 0.5) / n)
        for i in range(1, n + 1)
    ])

    theoretical_values = (
        mean_res + std_res * theoretical_quantiles
    )

    plt.figure(figsize=(7, 5))

    plt.scatter(
        theoretical_values,
        sorted_residuals,
        alpha=0.75
    )

    low = min(theoretical_values.min(), sorted_residuals.min())
    high = max(theoretical_values.max(), sorted_residuals.max())

    plt.plot(
        [low, high],
        [low, high],
        linestyle="--",
        label="Reference line"
    )

    plt.xlabel("Theoretical normal quantiles")
    plt.ylabel("Observed residual quantiles")
    plt.title("Residual Normality: Q-Q Plot")
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUT / "residual_qq_plot.png", dpi=150)
    plt.close()


# --------------------------------------------------
# 11. MAIN PROGRAM
# --------------------------------------------------

def main():

    OUT.mkdir(exist_ok=True)

    # Load dataset
    df = load_data()

    print("\nDATA PREVIEW")
    print(df.head())

    print(f"\nValid records: {len(df)}")

    # Descriptive statistics
    print("\nDESCRIPTIVE STATISTICS")
    print(df.describe().round(3))

    # Covariance and correlation
    print("\nCOVARIANCE MATRIX")
    print(df.cov().round(3))

    print("\nCORRELATION MATRIX")
    print(df.corr().round(3))

    # Prepare input and target
    X_raw = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    # Split dataset
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_manual(
        X_raw, y
    )

    # Standardize features
    X_train_scaled, X_test_scaled, x_mean, x_std = standardize_train_test(
        X_train_raw, X_test_raw
    )

    X_train = add_bias(X_train_scaled)
    X_test = add_bias(X_test_scaled)

    # Linear algebra
    xtx = X_train.T @ X_train

    print("\nLINEAR ALGEBRA")

    print("X transpose X:\n", np.round(xtx, 4))
    print("X transpose X shape:", xtx.shape)
    print("Rank of X:", np.linalg.matrix_rank(X_train))
    print("Rank of X transpose X:", np.linalg.matrix_rank(xtx))
    print("Determinant of X transpose X:", np.linalg.det(xtx))

    # Train Normal Equation
    w_ne = normal_equation(X_train, y_train)

    # Train Gradient Descent
    w_gd, losses = gradient_descent(X_train, y_train)

    # Predictions
    pred_ne = X_test @ w_ne
    pred_gd = X_test @ w_gd

    # Evaluation
    mse_ne = mse(y_test, pred_ne)
    mse_gd = mse(y_test, pred_gd)

    r2_ne = r_squared(y_test, pred_ne)
    r2_gd = r_squared(y_test, pred_gd)

    print("\nMODEL RESULTS")

    print(f"Normal Equation MSE: {mse_ne:.6f}")
    print(f"Normal Equation R2: {r2_ne:.6f}")

    print(f"Gradient Descent MSE: {mse_gd:.6f}")
    print(f"Gradient Descent R2: {r2_gd:.6f}")

    print("\nNORMAL EQUATION WEIGHTS")
    print(np.round(w_ne, 6))

    print("\nGRADIENT DESCENT WEIGHTS")
    print(np.round(w_gd, 6))

    # SVD
    singular_values = np.linalg.svd(X_train, compute_uv=False)

    energy = singular_values ** 2

    retained = energy[:min(2, len(energy))].sum() / energy.sum()

    print("\nSINGULAR VALUE DECOMPOSITION")
    print("Singular values:", np.round(singular_values, 4))
    print(f"Top 2 singular values retain {retained * 100:.2f}% of matrix energy.")

    # Central Limit Theorem
    rng = np.random.default_rng(7)

    means = [
        rng.choice(y, size=min(10, len(y)), replace=True).mean()
        for _ in range(1000)
    ]

    plt.figure(figsize=(7, 5))

    plt.hist(means, bins=25, edgecolor="black")

    plt.xlabel("Sample mean selling price (Rs. lakh)")
    plt.ylabel("Frequency")
    plt.title("Central Limit Theorem: Distribution of Sample Means")

    plt.tight_layout()
    plt.savefig(OUT / "clt_sample_means.png", dpi=150)
    plt.close()

    # Residuals
    residuals = y_test - pred_ne

    # Generate existing graphs
    save_plots(y_test, pred_ne, losses, residuals)

    # Generate fitted regression line graph
    save_regression_plots(
        X_raw, y, x_mean, x_std, w_ne
    )

    # Perform residual normality check
    check_residual_normality(residuals)

    # --------------------------------------------------
    # 12. SAVE COMPLETE MODEL RESULTS
    # --------------------------------------------------

    results = pd.DataFrame({

        "Method": [
            "Normal Equation",
            "Gradient Descent"
        ],

        "MSE": [
            mse_ne,
            mse_gd
        ],

        "R2": [
            r2_ne,
            r2_gd
        ],

        "Intercept": [
            w_ne[0],
            w_gd[0]
        ],

        "Age_Coefficient": [
            w_ne[1],
            w_gd[1]
        ],

        "Km_Coefficient": [
            w_ne[2],
            w_gd[2]
        ],

        "Engine_Coefficient": [
            w_ne[3],
            w_gd[3]
        ],

        "Epochs": [
            0,
            EPOCHS
        ]
    })

    results.to_csv(OUT / "model_results.csv", index=False)

    print("\nCOMPLETE MODEL RESULTS")
    print(results.round(6).to_string(index=False))

    # --------------------------------------------------
    # 13. PREDICT NEW CAR PRICE
    # --------------------------------------------------

    new_car = np.array([[5, 40000, 1200]], dtype=float)

    new_scaled = (new_car - x_mean) / x_std

    predicted_price = (
        add_bias(new_scaled) @ w_ne
    ).item()

    print("\nNEW CAR PREDICTION")

    print("Age: 5 years")
    print("Kilometres: 40,000 km")
    print("Engine: 1200 CC")

    print(f"Estimated selling price: Rs. {predicted_price:.2f} lakh")

    print("\nAll plots and model_results.csv saved in outputs/.")
    print("\nProject execution completed successfully.")


if __name__ == "__main__":
    main()
