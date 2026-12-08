import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import linear_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

df_train = pd.read_csv("train.csv")

missing_values = df_train.isnull().sum()


for feature in df_train.columns[:1]:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df_train[feature])
    plt.title(f"Box Plot of {feature}")
    plt.show()
    plt.close()


Q1 = df_train.quantile(0.25)
Q3 = df_train.quantile(0.75)
IQR = Q3 - Q1

condition = ~((df_train < (Q1 - 1.5 * IQR)) | (df_train > (Q3 + 1.5 * IQR))).any(axis=1)

df = df_train.loc[condition, df_train.columns]


numeric_features = df.select_dtypes(include=["number"]).columns

scaler = StandardScaler()
df[numeric_features] = scaler.fit_transform(df[numeric_features])


duplicates = df.duplicated()


num_vars = df.shape[1]
n_cols = 4
n_rows = -(-num_vars // n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))

axes = axes.flatten()


for i, column in enumerate(df.drop(columns=["id"]).columns):
    df[column].hist(ax=axes[i], bins=20, edgecolor="black")

    axes[i].set_title(column)
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Frequency")


for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])


plt.tight_layout()
plt.show()


target_corr = df.corr()["FloodProbability"]

target_corr_sorted = target_corr.abs().sort_values(ascending=False)


plt.figure(figsize=(10, 6))

target_corr_sorted.plot(kind="bar")

plt.title(f"Correlation with Flood Probability")
plt.xlabel("Variables")
plt.ylabel("Correlation Coefficient")

plt.show()


x = df.drop(columns=["FloodProbability"])
y = df["FloodProbability"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)


# LARS

lars = linear_model.Lars(n_nonzero_coefs=1).fit(x_train, y_train)

pred_lars = lars.predict(x_test)


mae_lars = mean_absolute_error(y_test, pred_lars)
mse_lars = mean_squared_error(y_test, pred_lars)
r2_lars = r2_score(y_test, pred_lars)


data = {"MAE": mae_lars, "MSE": mse_lars, "R2": r2_lars}


df_results = pd.DataFrame(data, index=["Lars"])


# Linear Regression

LR = LinearRegression().fit(x_train, y_train)

pred_LR = LR.predict(x_test)

mae_LR = mean_absolute_error(y_test, pred_LR)
mse_LR = mean_squared_error(y_test, pred_LR)
r2_LR = r2_score(y_test, pred_LR)


df_results.loc["Linear regression"] = [mae_LR, mse_LR, r2_LR]


# Gradient Boosting Regressor

GBR = GradientBoostingRegressor(random_state=184)

GBR.fit(x_train, y_train)

pred_GBR = GBR.predict(x_test)

mae_GBR = mean_absolute_error(y_test, pred_GBR)
mse_GBR = mean_squared_error(y_test, pred_GBR)
r2_GBR = r2_score(y_test, pred_GBR)


df_results.loc["GradientBoostingRegressor"] = [mae_GBR, mse_GBR, r2_GBR]


# Output

print(df_train)

print(df_train.info())

print(df_train.describe(include="all"))

print(missing_values[missing_values > 0])

print(df)

print(numeric_features)

print("Baris duplikat:")
print(df[duplicates])

print(df.describe(include="all"))

print("jumlah data: ", len(x))

print("jumlah data latih: ", len(x_train))

print("jumlah data latih: ", len(x_test))


print(f"MAE: {mae_lars}")
print(f"MSE: {mse_lars}")
print(f"R²: {r2_lars}")


print(f"MAE: {mae_LR}")
print(f"MSE: {mse_LR}")
print(f"R²: {r2_LR}")


print(f"MAE: {mae_GBR}")
print(f"MSE: {mse_GBR}")
print(f"R²: {r2_GBR}")


print(df_results)


# .\.venv\Scripts\Activate.ps1 buat ke mode .venv
