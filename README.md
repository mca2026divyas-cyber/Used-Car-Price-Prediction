# Used Car Price Prediction — Case Study 3

## 1. Project Overview

Used Car Price Prediction is a beginner-friendly Python machine learning project that estimates the selling price of a used car using Multiple Linear Regression.

The project implements Linear Regression from scratch using NumPy. It compares two optimization methods:

- Normal Equation
- Gradient Descent

It also demonstrates important mathematical and statistical concepts such as covariance, correlation, matrix operations, Singular Value Decomposition (SVD), the Central Limit Theorem (CLT), and residual normality analysis.

## 2. Project Objectives

- Understand how used car prices can be estimated using mathematical models.
- Study the relationship between car features and selling price.
- Implement Multiple Linear Regression using NumPy.
- Compare Normal Equation and Gradient Descent.
- Calculate model performance using MSE and R².
- Understand statistical and linear algebra concepts.
- Visualize model predictions and errors.
- Analyze regression residuals using statistical methods.

## 3. Dataset Description

The project currently uses:

`data/used_cars_sample.csv`

**Important dataset note:** The current dataset contains 100 synthetic teaching records. It is created for demonstrating the project workflow and is not the official CarDekho dataset or verified real marketplace data.

### Dataset Features

| Column | Description | Unit |
|---|---|---|
| age | Age of the car | Years |
| km_driven | Distance travelled | Kilometres |
| engine | Engine capacity | CC |
| selling_price | Selling price | Rs. lakh |

- Total records: 100
- Input features: 3
- Target variable: 1
- Missing values after cleaning: 0

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- VS Code
- Jupyter Notebook

## 5. Project Structure

```text
Used_Car_Price_Prediction/
│
├── data/
│   └── used_cars_sample.csv
│
├── notebooks/
│   └── used_car_price_prediction.ipynb
│
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── clt_sample_means.png
│   ├── loss_curve.png
│   ├── model_results.csv
│   ├── residual_plot.png
│   ├── regression_line.png
│   ├── residual_normality.png
│   └── residual_qq_plot.png
│
├── src/
│   └── main.py
│
├── .venv/
├── DATA_DICTIONARY.md
├── README.md
├── REPORT_TEMPLATE.md
└── requirements.txt
```

## 6. Installation and Setup (Mac / VS Code)

### Step 1: Open the Project

Open the `Used_Car_Price_Prediction` folder in VS Code.

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Step 3: Activate the Environment

```bash
source .venv/bin/activate
```

### Step 4: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## 7. How to Run the Project

Open the VS Code terminal and execute:

```bash
python src/main.py
```

The program performs the following operations:

1. Loads the dataset.
2. Cleans and validates the data.
3. Displays descriptive statistics.
4. Calculates covariance and correlation matrices.
5. Splits the dataset into training and testing data.
6. Standardizes input features using training data statistics.
7. Implements Linear Regression using the Normal Equation.
8. Implements Gradient Descent.
9. Calculates MSE and R² on the test dataset.
10. Performs Singular Value Decomposition (SVD) analysis.
11. Demonstrates the Central Limit Theorem.
12. Generates actual vs predicted and regression line graphs.
13. Generates the Gradient Descent loss curve and residual plot.
14. Performs residual normality analysis.
15. Generates residual histogram and Q-Q plot.
16. Saves model results in CSV format.
17. Displays an example used car price prediction.

## 8. Mathematical Concepts Implemented

### 8.1 Descriptive Statistics

Calculates:

- Mean
- Variance
- Standard deviation
- Minimum and maximum
- Quartiles

### 8.2 Covariance and Correlation

Used to understand the relationship between input features and selling price.

Covariance measures how two variables change together, while correlation measures the strength and direction of their relationship.

### 8.3 Multiple Linear Regression

Uses three independent variables:

- Age
- Kilometres driven
- Engine capacity

The model estimates the selling price using a linear equation:

`Y = W0 + W1X1 + W2X2 + W3X3`

Where:

- Y = Predicted selling price
- W0 = Intercept
- W1, W2, W3 = Model coefficients
- X1 = Car age
- X2 = Kilometres driven
- X3 = Engine capacity

### 8.4 Normal Equation

Calculates model weights using the pseudoinverse:

`W = pinv(X) × Y`

### 8.5 Mean Squared Error (MSE)

Measures the average squared difference between actual and predicted prices.

A lower MSE indicates smaller prediction errors.

### 8.6 R-Squared (R²)

Measures how well the regression model explains the variation in the target variable.

A value closer to 1 indicates a better fit on the evaluated dataset.

### 8.7 Gradient Descent

Updates model weights iteratively to minimize the Mean Squared Error.

The project uses a learning rate of 0.03 and 3,000 training epochs.

### 8.8 Singular Value Decomposition (SVD)

Analyzes singular values and calculates the percentage of matrix energy retained by the top two singular values.

### 8.9 Central Limit Theorem (CLT)

Demonstrates the distribution of 1,000 sample means calculated from repeated random samples of selling prices.

Each sample contains 10 records, selected with replacement.

### 8.10 Residual Analysis

Residuals represent the difference between actual and predicted selling prices.

`Residual = Actual Price - Predicted Price`

Residual analysis helps understand prediction errors and evaluate model assumptions.

### 8.11 Jarque-Bera Normality Test

Uses residual skewness and kurtosis to calculate the Jarque-Bera statistic.

The test helps assess whether the residual distribution differs significantly from a normal distribution.

An approximate p-value is calculated using the chi-square distribution with two degrees of freedom.

A p-value above 0.05 indicates that there is not sufficient evidence to reject the normality assumption. This does not prove that the residuals are normally distributed.

### 8.12 Q-Q Plot

The Quantile-Quantile (Q-Q) plot compares observed residual quantiles with theoretical normal quantiles.

Points closer to the reference line suggest that the residuals are approximately normally distributed.

## 9. Training and Testing

The dataset is divided into:

| Dataset | Percentage | Records |
|---|---:|---:|
| Training data | 80% | 80 |
| Testing data | 20% | 20 |
| Total | 100% | 100 |

A fixed random seed of 42 is used for the split to make the results reproducible.

Feature standardization uses the training dataset's mean and standard deviation to prevent data leakage from the test dataset.

## 10. Model Results

The following results were obtained by executing `src/main.py`.

| Evaluation Metric | Normal Equation | Gradient Descent |
|---|---:|---:|
| Mean Squared Error (MSE) | 0.2044 | 0.2044 |
| R-Squared (R²) | 0.9379 | 0.9379 |

Both models produce practically identical results.

The R² value of approximately 0.9379 indicates that the model explains about 93.79% of the variation in selling prices within this test dataset.

The MSE is approximately 0.2044 in squared lakh units.

**Note:** These results are from a small synthetic teaching dataset. They should not be interpreted as proof of real-world used-car pricing accuracy.

## 11. Example Prediction

The project demonstrates a prediction for a car with:

- Age: 5 years
- Kilometres driven: 40,000 km
- Engine capacity: 1200 CC

**Estimated selling price: Rs. 7.52 lakh**

This is an example generated by the trained Normal Equation model.

## 12. Graphs and Visualizations

The project generates seven graphs.

### 12.1 Actual vs Predicted Price

File: `outputs/actual_vs_predicted.png`

Compares actual selling prices with predicted selling prices. Points closer to the ideal diagonal line indicate more accurate predictions.

### 12.2 Gradient Descent Loss Curve

File: `outputs/loss_curve.png`

Shows how training MSE changes over the training epochs. A decreasing curve indicates that Gradient Descent is minimizing the training error.

### 12.3 Residual Plot

File: `outputs/residual_plot.png`

Displays the difference between actual and predicted prices. Residuals scattered around zero help assess prediction errors.

### 12.4 Central Limit Theorem

File: `outputs/clt_sample_means.png`

Displays the distribution of sample mean selling prices obtained from repeated random sampling.

### 12.5 Regression Line Graph

File: `outputs/regression_line.png`

Displays car age against actual selling price, along with a fitted regression line.

The other input features, kilometres driven and engine capacity, are held at their training means while generating the fitted line.

### 12.6 Residual Normality Histogram

File: `outputs/residual_normality.png`

Displays the distribution of model residuals and compares it with a fitted normal distribution curve.

### 12.7 Residual Q-Q Plot

File: `outputs/residual_qq_plot.png`

Compares observed residual quantiles with theoretical normal quantiles to visually assess residual normality.

## 13. Output Files

The program automatically creates and updates the `outputs/` folder.

| File | Purpose |
|---|---|
| actual_vs_predicted.png | Prediction comparison graph |
| loss_curve.png | Gradient Descent loss graph |
| residual_plot.png | Prediction error graph |
| clt_sample_means.png | CLT histogram |
| regression_line.png | Fitted regression line graph |
| residual_normality.png | Residual histogram and normal curve |
| residual_qq_plot.png | Residual Q-Q plot |
| model_results.csv | Model performance results |

## 14. Limitations

- The current dataset is small and synthetic.
- It does not represent verified real-world marketplace prices.
- Only three input features are used.
- Other factors such as brand, model, fuel type, transmission, mileage condition and location are not included.
- The residual normality test uses only 20 test observations, so its result should be interpreted cautiously.
- The model is intended for educational demonstration, not professional vehicle valuation.

## 15. Future Scope

The project can be improved by:

- Using a verified real-world CarDekho dataset.
- Increasing the number of records.
- Adding more relevant car features.
- Comparing additional machine learning algorithms.
- Developing a web application using Flask or Streamlit.
- Creating an interactive interface for price prediction.
- Improving model evaluation with cross-validation.
- Testing model performance on independent real-world datasets.

## 16. Conclusion

The Used Car Price Prediction project demonstrates how Multiple Linear Regression can estimate used car selling prices using Python and NumPy.

It implements the Normal Equation and Gradient Descent from scratch and compares their performance using MSE and R².

The project also provides practical demonstrations of statistics, linear algebra, SVD, the Central Limit Theorem, regression visualization and residual normality analysis.

The successful execution of the program confirms that the implementation, model calculations, predictions and visualizations are working on the current synthetic teaching dataset.

## 17. References

- Python Documentation: https://docs.python.org/3/
- NumPy Documentation: https://numpy.org/doc/
- Pandas Documentation: https://pandas.pydata.org/docs/
- Matplotlib Documentation: https://matplotlib.org/stable/
- Scikit-learn Documentation: https://scikit-learn.org/stable/
