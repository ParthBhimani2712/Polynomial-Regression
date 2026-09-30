# Polynomial Regression

This is a short scikit-learn demo of why **polynomial features** are needed when the underlying relationship is non-linear. The notebook generates noisy synthetic quadratic data, fits a plain linear regression (which underfits badly), and then fits a linear regression on degree-2 polynomial features, which recovers the true curve almost exactly.

## Dataset

The data is synthetic and generated in the notebook, so no data file is needed:

```python
x = 6 * np.random.rand(200, 1) - 3                      # 200 points, x in [-3, 3)
y = 0.8 * x**2 + 0.9 * x + 2 + np.random.rand(200, 1) - 3
```

The noise term `np.random.rand(...) - 3` is uniform on [-3, -2), so the effective intercept is about 2 − 2.5 = **−0.5**.

## Approach

1. Split the data 80/20 into train and test sets (`train_test_split(test_size=0.2)`).
2. **Baseline:** fit `LinearRegression` on the raw `x`.
3. **Polynomial:** fit `LinearRegression` on `PolynomialFeatures(degree=2, include_bias=True)`, which gives the terms `[1, x, x²]`.
4. Compare R² on the test set, inspect the learned coefficients, and plot the predictions over `np.linspace(-3, 3, 200)` against the training and test points.

## Results

From the saved notebook outputs:

| Model | Test R² |
|---|---|
| Linear regression (raw x) | 0.170 |
| Linear regression on degree-2 polynomial features | **0.983** |

Learned polynomial model: `y ≈ 0.804·x² + 0.908·x − 0.506`. This closely matches the generating function `0.8·x² + 0.9·x + (2 − 2.5)`.

## How to run

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook Polynomial_Linear_Regression.ipynb
```

## Repository structure

```
Polynomial-Regression/
├── Polynomial_Linear_Regression.ipynb   # data generation, both models, plots
└── README.md
```

## Notes and limitations

- No random seed is set, so a re-run will give slightly different data, R² values and coefficients.
- `StandardScaler` and `Pipeline` are imported but never used.
- The polynomial fitted-curve plot uses `plt.plot` over unsorted `x_train`, so the red line zig-zags. The final scatter plot over `np.linspace` shows the fitted curve cleanly.
