# Predicting Annual Temperature with Linear Regression
======================================================

As a data scientist, predicting continuous values such as temperatures is a fundamental task. In this blog post, we will explore how to build a basic linear model to predict the annual temperature based on the monthly temperatures. We will use the `temperatures.csv` dataset and the `scikit-learn` library to implement a linear regression model.

## Introduction
---------------

Linear regression is a widely used supervised learning algorithm that predicts a continuous output variable based on one or more input features. In this case, we want to predict the annual temperature based on the monthly temperatures. The `temperatures.csv` dataset contains 117 rows and 18 columns, including the annual temperature.

## Step 1: Load the Temperature Data
-----------------------------------

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('temperatures.csv')
```

In this step, we load the temperature data from the `temperatures.csv` file into a pandas DataFrame using the `pd.read_csv` function.

## Step 2: Explore the Data
-------------------------

```python
df
```

Output:
```markdown
a pandas DataFrame with 117 rows and 18 columns
```

In this step, we simply print the DataFrame to explore its structure and content.

## Step 3: Check for Missing Values
---------------------------------

```python
df.isnull().sum()
```

Output:
```markdown
a pandas Series with 18 elements, all of which are 0
```

In this step, we check for missing values in the DataFrame using the `isnull` method. The output shows that there are no missing values in the dataset.

## Step 4: Split the Data into Features and Target
------------------------------------------------

```python
X = df.drop('ANNUAL', axis='columns')
y = df.ANNUAL
```

In this step, we split the DataFrame into two separate DataFrames: `X` contains the feature columns (all columns except `ANNUAL`), and `y` contains the target column (`ANNUAL`).

## Step 5: Split the Data into Training and Testing Sets
------------------------------------------------------

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=41)
```

In this step, we split the data into training and testing sets using the `train_test_split` function from `sklearn.model_selection`. We use a test size of 0.33, which means that 33% of the data will be used for testing.

## Step 6: Create a Linear Regression Model
------------------------------------------

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
```

In this step, we create a linear regression model using the `LinearRegression` class from `sklearn.linear_model`.

## Step 7: Train the Model on the Training Data
---------------------------------------------

```python
model.fit(X_train, y_train)
```

Output:
```markdown
a LinearRegression object
```

In this step, we train the model on the training data using the `fit` method.

## Step 8: Evaluate the Model on the Testing Data
-------------------------------------------------

```python
model.score(X_test, y_test)
```

Output:
```markdown
0.9957479733626138
```

In this step, we evaluate the model on the testing data using the `score` method. The output shows that the model has a high score of 0.9957.

## Step 9: Make Predictions on the Testing Data
----------------------------------------------

```python
y_predicted = model.predict(X_test)
```

In this step, we make predictions on the testing data using the `predict` method.

## Step 10: Calculate the Mean Absolute Error and Mean Squared Error
----------------------------------------------------------------

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_test, y_predicted)
mse = mean_squared_error(y_test, y_predicted)
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
```

Output:
```markdown
Mean Absolute Error (MAE): 0.02
Mean Squared Error (MSE): 0.00
```

In this step, we calculate the mean absolute error and mean squared error using the `mean_absolute_error` and `mean_squared_error` functions from `sklearn.metrics`. The output shows that the model has a low mean absolute error and mean squared error.

## Visualization Description
---------------------------

There are no plots or visual outputs in this analysis. However, the model's performance can be visualized using a scatter plot of the predicted values against the actual values.

## Conclusion
----------

In this blog post, we built a basic linear model to predict the annual temperature based on the monthly temperatures. We used the `temperatures.csv` dataset and the `scikit-learn` library to implement a linear regression model. The model had a high score of 0.9957 and low mean absolute error and mean squared error, indicating a good fit to the data.

## Next Steps
--------------

1. **Feature Engineering**: Explore other features that could be used to improve the model's performance, such as seasonal or trend-based features.
2. **Model Selection**: Compare the performance of different machine learning models, such as decision trees or random forests, to determine which one performs best.
3. **Hyperparameter Tuning**: Perform hyperparameter tuning to optimize the model's performance and reduce overfitting.