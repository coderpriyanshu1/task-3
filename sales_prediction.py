# -----------------------------------
# IMPORT LIBRARIES
# -----------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------
# LOAD DATASET
# -----------------------------------
df = pd.read_csv("advertising.csv")

# -----------------------------------
# INITIAL INSPECTION
# -----------------------------------
print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------------
# EXPLORATORY DATA ANALYSIS (EDA)
# -----------------------------------

# Scatter plots
plt.figure(figsize=(6,4))
sns.scatterplot(x='TV', y='Sales', data=df)
plt.title("TV vs Sales")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='Radio', y='Sales', data=df)
plt.title("Radio vs Sales")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='Newspaper', y='Sales', data=df)
plt.title("Newspaper vs Sales")
plt.show()

# Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------------
# FEATURE SELECTION
# -----------------------------------
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# MODEL TRAINING
# -----------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------------
# PREDICTION
# -----------------------------------
y_pred = model.predict(X_test)

# -----------------------------------
# EVALUATION
# -----------------------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# -----------------------------------
# REGRESSION LINE PLOT
# -----------------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

# -----------------------------------
# MODEL COEFFICIENTS
# -----------------------------------
coeff_df = pd.DataFrame(
    model.coef_,
    X.columns,
    columns=['Coefficient']
)

print("\nFeature Importance:")
print(coeff_df)

# -----------------------------------
# SAVE PREDICTIONS
# -----------------------------------
results = pd.DataFrame({
    'Actual Sales': y_test,
    'Predicted Sales': y_pred
})

results.to_csv("sales_predictions.csv", index=False)


print("\n✅ Sales Prediction Task Completed!")