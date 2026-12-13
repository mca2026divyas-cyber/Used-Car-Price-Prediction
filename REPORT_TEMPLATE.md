# USED CAR PRICE PREDICTION

## Case Study Report

**Project Title:** Used Car Price Prediction Using Mathematical and Statistical Methods

---

# 1. Introduction

The used-car market is growing rapidly because many customers prefer purchasing pre-owned vehicles at affordable prices. However, deciding the correct selling price of a used car is difficult because the price depends on several factors, such as the vehicle's age, kilometres driven, engine capacity and condition.

A dealership needs to estimate a fair selling price to avoid selling a vehicle at a loss or setting a price that is too high for customers.

The purpose of this project is to develop a Used Car Price Prediction system using Python, statistics and machine learning concepts.

The system analyses vehicle information and estimates its selling price using mathematical techniques such as Multiple Linear Regression, the Normal Equation, Gradient Descent and Singular Value Decomposition (SVD).

## 1.1 Objectives

The main objectives are:

1. To understand the factors affecting used-car prices.
2. To load and clean used-car data.
3. To perform statistical analysis on the dataset.
4. To calculate mean, variance, covariance and correlation.
5. To implement Linear Regression using the Normal Equation.
6. To understand and implement Gradient Descent.
7. To study Singular Value Decomposition.
8. To evaluate prediction performance using MSE and R².
9. To visualize actual and predicted prices using graphs.
10. To analyse regression residuals and their distribution.
11. To demonstrate how mathematical models can support initial pricing decisions.

## 1.2 Problem Statement

Used-car dealerships often estimate vehicle prices manually. Manual estimation may result in inconsistent prices and incorrect decisions.

This project addresses the problem by using vehicle information to develop a mathematical prediction model.

The model takes vehicle details as input and predicts an estimated selling price.

---

# 2. Dataset Description

The dataset contains information about used cars and their selling prices.

The model uses vehicle-related features to identify the relationship between car characteristics and selling price.

## 2.1 Dataset Source

**Dataset file:** `used_cars_sample.csv`

**Dataset location:** `data/used_cars_sample.csv`

The project currently uses a sample dataset containing 100 synthetic teaching records. The original source has not been independently verified. Therefore, it is not claimed to be official CarDekho data or verified real marketplace data.

- Total records before cleaning: 100
- Valid records after cleaning: 100
- Missing values in initial inspection: 0
- Total columns: 4

## 2.2 Features Used

| Feature | Description | Unit |
|---|---|---|
| age | Age of the car | Years |
| km_driven | Total distance travelled | Kilometres |
| engine | Engine capacity | CC |
| selling_price | Selling price of the car | Rs. lakh |

The dataset contains three independent input features and one dependent target variable.

## 2.3 Input and Output Variables

**Input variables (Independent Variables):**

- `age` – Age of the car.
- `km_driven` – Total kilometres driven.
- `engine` – Engine capacity.

**Target variable (Dependent Variable):**

- `selling_price` – Selling price of the car.

The input variables are used by the model to predict the target variable.

## 2.4 Data Cleaning and Validation

Data cleaning is performed using Pandas and NumPy before applying the prediction model.

The following operations are performed:

1. Loading the dataset using Pandas.
2. Checking whether the required columns exist.
3. Converting the selected columns into numeric values.
4. Replacing infinite values with missing values.
5. Removing rows containing missing or invalid numeric values.
6. Checking that age and kilometres driven are non-negative.
7. Checking that selling price is positive.
8. Checking that at least five valid records remain.
9. Preparing the cleaned dataset for model training.

During the initial dataset inspection, 100 records and four columns were found. No missing values were detected.

**Note:** The current implementation does not explicitly remove duplicate records.

## 2.5 Dataset Limitations

The dataset has the following limitations:

- It contains only 100 synthetic sample records.
- Its original source has not been independently verified.
- Vehicle condition is not included as a separate feature.
- Brand reputation and model popularity may affect prices.
- Market demand changes over time.
- Location-based price differences may not be captured.
- The available features may not explain every factor affecting price.

Therefore, the model provides an educational price estimate rather than a guaranteed market value.

---

# 3. Mathematical Methodology

This project uses mathematical and statistical concepts to understand the dataset and predict used-car prices.

## 3.1 Feature Matrix and Bias Column

Linear Regression uses input features to estimate the target value.

The feature matrix is represented by:

\[
X =
\begin{bmatrix}
1 & x_{11} & x_{12} & x_{13}\\
1 & x_{21} & x_{22} & x_{23}\\
\vdots & \vdots & \vdots & \vdots\\
1 & x_{n1} & x_{n2} & x_{n3}
\end{bmatrix}
\]

Where:

- First column represents the bias or intercept.
- \(x_1\) represents car age.
- \(x_2\) represents kilometres driven.
- \(x_3\) represents engine capacity.
- \(n\) represents the number of records.

The target vector is:

\[
Y =
\begin{bmatrix}
y_1\\
y_2\\
\vdots\\
y_n
\end{bmatrix}
\]

Here, \(Y\) represents the actual selling prices.

The prediction model is:

\[
\hat{Y}=X\theta
\]

Where:

- \(X\) = Feature matrix.
- \(\theta\) = Model parameters.
- \(\hat{Y}\) = Predicted selling prices.

## 3.2 Mean

Mean is the average value of a dataset.

Formula:

\[
\bar{x}=\frac{\sum_{i=1}^{n}x_i}{n}
\]

It is used to understand the average age, kilometres driven, engine capacity and selling price of the cars.

## 3.3 Variance

Variance measures how far the values are spread from their mean.

Population variance:

\[
\sigma^2=\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n}
\]

Sample variance:

\[
s^2=\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}
\]

Variance helps identify the amount of variation in vehicle features and selling prices.

## 3.4 Covariance

Covariance measures how two variables change together.

\[
Cov(X,Y)=
\frac{\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})}{n-1}
\]

Positive covariance indicates that two variables tend to increase together.

Negative covariance indicates that when one variable increases, the other tends to decrease.

For example, car age has a negative covariance with selling price in the current dataset.

## 3.5 Correlation

Correlation measures the strength and direction of the relationship between two variables.

\[
r=\frac{Cov(X,Y)}{s_Xs_Y}
\]

The correlation value lies between -1 and +1.

- +1 indicates a perfect positive relationship.
- -1 indicates a perfect negative relationship.
- 0 indicates no linear relationship.

The correlation analysis of the current dataset shows:

| Feature | Correlation with selling price |
|---|---:|
| age | -0.842 |
| km_driven | -0.444 |
| engine | 0.416 |

**Interpretation:**

- Age has a strong negative linear relationship with selling price.
- Kilometres driven has a negative linear relationship with selling price.
- Engine capacity has a positive linear relationship with selling price.

These values describe relationships in the sample dataset and do not prove causation.

## 3.6 Multiple Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict a continuous numerical value.

The general equation is:

\[
\hat{y}=\theta_0+\theta_1x_1+\theta_2x_2+\theta_3x_3
\]

Where:

- \(\theta_0\) = Intercept.
- \(\theta_1\) = Coefficient of car age.
- \(\theta_2\) = Coefficient of kilometres driven.
- \(\theta_3\) = Coefficient of engine capacity.

The algorithm finds coefficients that minimize prediction errors.

## 3.7 Normal Equation

The Normal Equation is a mathematical method used to calculate Linear Regression coefficients directly.

A commonly written form is:

\[
\theta=(X^TX)^{-1}X^TY
\]

However, the project uses the pseudoinverse for numerical stability:

\[
\theta=X^+Y
\]

The implementation is:

```python
def normal_equation(X, y):
    return np.linalg.pinv(X) @ y
```

The pseudoinverse is useful when a matrix is singular or nearly singular.

**Advantages:**

- Does not require repeated iterations.
- Calculates coefficients directly.
- Useful for smaller datasets.

## 3.8 Mean Squared Error (MSE)

Mean Squared Error measures the average squared difference between actual and predicted values.

Formula:

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

Where:

- \(y_i\) = Actual price.
- \(\hat{y}_i\) = Predicted price.
- \(n\) = Number of observations.

A lower MSE generally indicates better prediction performance when comparing models on the same evaluation dataset.

## 3.9 R-Squared (R²)

R² measures how much variation in the target variable is explained by the model.

Formula:

\[
R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}
{\sum(y_i-\bar{y})^2}
\]

Interpretation:

- R² close to 1 indicates that the model explains a large proportion of the variation.
- R² close to 0 indicates that the model explains little of the variation compared with predicting the mean.
- R² can also be negative when the model performs worse than the mean baseline on the evaluation data.

## 3.10 Gradient Descent

Gradient Descent is an optimization algorithm used to minimize the cost function by updating model parameters repeatedly.

The project minimizes Mean Squared Error:

\[
J(\theta)=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
\]

The parameter update rule is:

\[
\theta_j :=
\theta_j-\alpha\frac{\partial J(\theta)}{\partial\theta_j}
\]

The partial derivative is:

\[
\frac{\partial J(\theta)}{\partial\theta_j}
=
\frac{2}{n}\sum_{i=1}^{n}
(\hat{y}_i-y_i)x_{ij}
\]

Where:

- \(\theta_j\) = Model parameter.
- \(\alpha\) = Learning rate.
- \(n\) = Number of training records.
- \(x_{ij}\) = Feature value.

The implementation uses batch Gradient Descent:

```python
gradient = (2 / m) * (X.T @ errors)
weights -= learning_rate * gradient
```

Project settings:

- Learning rate: 0.03
- Epochs: 3000
- Initial weights: Zero

The algorithm updates the coefficients until the error becomes small and stable.

**Advantages:**

- Suitable for larger datasets.
- Uses iterative optimization.
- Can be applied when direct matrix calculations are expensive.

## 3.11 Singular Value Decomposition (SVD)

Singular Value Decomposition is a matrix factorization technique.

It represents a matrix as:

\[
X=U\Sigma V^T
\]

Where:

- \(U\) = Left singular vectors.
- \(\Sigma\) = Diagonal matrix of singular values.
- \(V^T\) = Transpose of right singular vectors.

SVD is useful for understanding matrix structure, numerical stability and dimensionality reduction.

The pseudoinverse can also be calculated using SVD:

\[
X^+=V\Sigma^+U^T
\]

In this project, SVD is used to calculate the proportion of matrix energy retained by the two largest singular values.

The energy is calculated using squared singular values:

\[
E=\frac{\sum_{i=1}^{2}\sigma_i^2}
{\sum_{i=1}^{r}\sigma_i^2}\times100
\]

The project output shows that the top two singular values retain approximately 57.30% of matrix energy.

## 3.12 Train-Test Split and Standardization

The dataset is divided into two parts:

- Training data: Used to train the model.
- Testing data: Used to evaluate the model on unseen records.

The project uses an 80:20 split.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training data | 80% | 80 |
| Testing data | 20% | 20 |
| Total | 100% | 100 |

A fixed random seed of 42 is used for reproducibility.

The input features are standardized using the training dataset's mean and standard deviation.

Formula:

\[
z=\frac{x-\mu}{\sigma}
\]

The same training mean and standard deviation are applied to the test dataset and new car inputs. This avoids using test data statistics during training.

## 3.13 Residual Analysis and Normality

A residual is the difference between the actual value and the predicted value.

\[
Residual=Actual\ Value-Predicted\ Value
\]

Residual analysis helps evaluate prediction errors and identify possible patterns that the model has not captured.

The project includes residual analysis using:

- Residual plots.
- A residual histogram.
- A normal distribution reference curve.
- A Q-Q plot.
- A Jarque-Bera normality diagnostic.

The Jarque-Bera test uses residual skewness and kurtosis to assess whether the residual distribution differs from a normal distribution.

A p-value greater than 0.05 means there is insufficient evidence to reject the normality assumption at the 5% significance level. A p-value of 0.05 or below indicates evidence against normality.

**Important:** The test dataset contains only 20 records. Therefore, the normality test has limited statistical power and should be treated as a diagnostic rather than conclusive proof of normality.

---

# 4. Implementation

The project is implemented using Python and scientific computing libraries.

## 4.1 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Mathematical and matrix calculations |
| Pandas | Data loading and manipulation |
| Matplotlib | Graph generation |
| Jupyter Notebook | Interactive code execution |
| VS Code | Development environment |

## 4.2 Main Implementation Steps

1. Import the required Python libraries.
2. Load the used-car CSV dataset.
3. Validate the required columns.
4. Clean missing and invalid values.
5. Select input features and target variable.
6. Calculate descriptive statistics.
7. Calculate covariance and correlation.
8. Split the dataset into training and testing sets.
9. Standardize the input features using training statistics.
10. Create the feature matrix with a bias column.
11. Calculate coefficients using the Normal Equation.
12. Implement Gradient Descent.
13. Evaluate both models using test data.
14. Perform SVD analysis.
15. Demonstrate the Central Limit Theorem.
16. Analyse model residuals and their distribution.
17. Generate graphs and save model results.
18. Predict the price of a new vehicle.

## 4.3 Prediction Example

The model accepts vehicle information and returns an estimated selling price.

**Example input:**

- Car age: 5 years.
- Kilometres driven: 40,000 km.
- Engine capacity: 1200 CC.

**Example predicted price: Rs. 7.52 lakh**

This is an example output from the trained Normal Equation model.

The prediction depends on the input values and the trained model.

---

# 5. Results and Analysis

The model's performance is evaluated using Mean Squared Error and R-Squared on the testing dataset.

## 5.1 Model Performance

The following values are taken from the actual execution of `src/main.py` and the `outputs/model_results.csv` file.

| Evaluation Metric | Normal Equation | Gradient Descent |
|---|---:|---:|
| MSE | 0.20438509984216874 | 0.20438509984216746 |
| R² | 0.9379413612898423 | 0.9379413612898427 |

**Interpretation:**

- Both algorithms achieved almost identical performance.
- Gradient Descent has a very slightly lower MSE.
- Gradient Descent has a very slightly higher R².
- The numerical difference is negligible.

The R² value of approximately 0.9379 indicates that the model explains about 93.79% of the variation in selling prices within the 20-record test dataset.

The MSE is approximately 0.2044 in squared lakh units.

These results apply only to the current synthetic teaching dataset and do not establish real-world marketplace accuracy.

## 5.2 Comparison of Algorithms

The Normal Equation calculates model coefficients directly using matrix operations.

Gradient Descent updates coefficients iteratively to minimize prediction error.

Based on the results, both methods converge to practically the same solution.

**Conclusion:** Both methods perform almost identically in this experiment.

## 5.3 Prediction Analysis

The model predicts used-car prices using the selected vehicle features.

The results indicate that the model explains a large proportion of the variation in the target values within the test dataset.

The predicted price can help demonstrate an initial pricing estimate. However, the actual market price may vary because of vehicle condition, brand, location, demand and other factors not included in the model.

## 5.4 Residual Normality Analysis

The project examines the distribution of prediction residuals using a histogram, normal distribution reference curve and Q-Q plot.

The Jarque-Bera diagnostic provides an additional statistical check based on skewness and kurtosis.

The actual test statistic and p-value should be taken from the latest execution of `src/main.py`, rather than assumed in advance.

Because the test dataset contains only 20 records, the normality result should be interpreted cautiously.

---

# 6. Graphs and Visualization

Graphs are used to understand the model's performance, prediction errors and statistical behaviour.

## 6.1 Actual vs Predicted Price Graph

**File:** `outputs/actual_vs_predicted.png`

This graph compares actual vehicle selling prices with prices predicted by the Normal Equation model on the test dataset.

The dashed diagonal line represents ideal predictions.

Points closer to the diagonal line indicate smaller differences between actual and predicted prices.

The graph shows that most predictions are close to the ideal line.

## 6.2 Gradient Descent Loss Curve

**File:** `outputs/loss_curve.png`

The loss curve shows how training Mean Squared Error changes during Gradient Descent iterations.

The loss decreases rapidly at the beginning and then becomes nearly constant.

This indicates that the optimization process is reducing the error and that the algorithm is approaching convergence.

## 6.3 Residual Plot

**File:** `outputs/residual_plot.png`

A residual is the difference between the actual and predicted value.

\[
Residual=Actual\ Price-Predicted\ Price
\]

The residual plot displays the residuals of the Normal Equation predictions against predicted selling prices.

- Residuals above zero indicate underprediction.
- Residuals below zero indicate overprediction.
- Residuals near zero indicate smaller prediction errors.

The graph shows residuals distributed around the zero line, although a few larger errors are present.

## 6.4 Central Limit Theorem (CLT) Graph

**File:** `outputs/clt_sample_means.png`

The Central Limit Theorem states that, under suitable conditions, the distribution of sample means approaches a normal distribution as the sample size increases.

In this project:

- 1,000 sample means are generated.
- Each sample contains 10 randomly selected selling prices.
- Sampling is performed with replacement.
- A histogram displays the distribution of sample means.

The graph demonstrates how repeated sampling produces a distribution of sample averages.

## 6.5 Regression Line Graph

**File:** `outputs/regression_line.png`

This graph displays the relationship between car age and selling price along with the fitted regression line.

The graph uses the trained regression model. Kilometres driven and engine capacity are held at their training-set mean values while car age varies.

The fitted line illustrates how the model's estimated selling price changes with car age when the other two features are kept fixed.

This is a two-dimensional illustration of a multiple linear regression model, not a separate one-feature model.

## 6.6 Residual Normality Histogram

**File:** `outputs/residual_normality.png`

This graph displays the distribution of model residuals using a histogram and a normal distribution reference curve.

It helps visually examine whether the residuals are approximately symmetric and bell-shaped.

The graph should be interpreted together with the Jarque-Bera diagnostic and Q-Q plot.

## 6.7 Residual Q-Q Plot

**File:** `outputs/residual_qq_plot.png`

A Quantile-Quantile (Q-Q) plot compares the observed residual quantiles with theoretical normal-distribution quantiles.

If the points lie approximately along the reference line, the residuals are more consistent with a normal distribution.

Large deviations from the line may indicate skewness, heavy tails or other departures from normality.

The plot is a diagnostic tool and does not independently prove that residuals are normally distributed.

---

# 7. Advantages of the Project

1. Provides quick price estimates for demonstration.
2. Reduces dependence on manual calculations.
3. Uses mathematical and statistical methods.
4. Helps understand relationships between vehicle features and selling price.
5. Demonstrates practical applications of Linear Regression.
6. Allows comparison between different optimization methods.
7. Provides graphs for understanding prediction performance.
8. Includes residual analysis and statistical diagnostics.
9. Can be extended with additional vehicle features.

# 8. Limitations of the Project

1. The dataset contains only 100 synthetic sample records.
2. Its original source has not been independently verified.
3. Prediction accuracy depends on dataset quality.
4. Vehicle condition is not included as a separate feature.
5. Brand and model popularity may influence actual prices.
6. Market demand changes over time.
7. Location-based price differences may not be captured.
8. The model may not perform equally well on all types of vehicles.
9. The test dataset is small, so evaluation results may vary.
10. The predicted price is an estimate, not a guaranteed selling price.

# 9. Future Scope

The project can be improved in the following ways:

1. Use a verified real-world used-car dataset.
2. Include more vehicle brands and models.
3. Add fuel type and transmission type.
4. Include vehicle ownership history.
5. Include accident and maintenance records.
6. Add location-based market information.
7. Compare Linear Regression with Random Forest and other algorithms.
8. Develop a web-based user interface.
9. Connect the system to a database.
10. Update the model using newer market data.
11. Provide price ranges instead of a single estimated value.
12. Improve model evaluation using a larger dataset.

---

# 10. Conclusion

The Used Car Price Prediction project demonstrates how mathematical and statistical techniques can be applied to a real-world business problem.

The project uses vehicle features such as age, kilometres driven and engine capacity to estimate the selling price of used cars.

The dataset contains 100 synthetic teaching records and four columns, with no missing values found during the initial inspection.

Statistical methods such as mean, variance, covariance and correlation help understand the dataset.

Multiple Linear Regression is used to build the prediction model. The Normal Equation and Gradient Descent demonstrate different mathematical approaches to model estimation and optimization.

SVD explains matrix factorization and helps analyse the information retained by singular values. The Central Limit Theorem demonstration illustrates the behaviour of repeated sample means.

Model performance is evaluated using Mean Squared Error and R-Squared. Both the Normal Equation and Gradient Descent achieve almost identical results, with an R² value of approximately 0.9379 on the test dataset.

Graphs such as Actual vs Predicted, Loss Curve, Residual Plot, CLT Histogram and Regression Line help understand model behaviour and prediction performance. Residual histogram and Q-Q plot diagnostics provide additional information about the distribution of prediction errors.

The system demonstrates how mathematical models can support initial used-car pricing decisions. However, its predictions should be treated as educational estimates because the current dataset is small and synthetic.

Overall, this project provides practical knowledge of Python programming, data analysis, statistics, linear algebra, optimization and machine learning.

---

# 11. References

1. Python Documentation – https://docs.python.org/3/
2. NumPy Documentation – https://numpy.org/doc/
3. Pandas Documentation – https://pandas.pydata.org/docs/
4. Matplotlib Documentation – https://matplotlib.org/stable/
5. Jupyter Documentation – https://docs.jupyter.org/

**Project dataset:** `data/used_cars_sample.csv`

---

**END OF CASE STUDY REPORT**
