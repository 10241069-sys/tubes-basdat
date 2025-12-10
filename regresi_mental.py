import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import MultiLabelBinarizer

df = pd.read_csv("dataset.csv")

mapping_hours = {
    "Less than 2": 1.5,
    "2 to 5": 3.5,
    "More than 5": 6
}

df["HoursSpent_num"] = df["HoursSpent"].map(mapping_hours)

mh_cols = [
    "Distraction", "Restlessness", "Anxiety", "ConcentrationDifficulty",
    "SelfComparison", "PostSentiment", "ValidationSeeking", "Depression",
    "ActivityInterestVariance", "Sleeplessness"
]

df["MH_Average"] = df[mh_cols].mean(axis=1)

X = df["HoursSpent_num"].values.reshape(-1, 1)
Y = df["MH_Average"].values

model = LinearRegression()
model.fit(X, Y)

Y_pred = model.predict(X)
r_sq = r2_score(Y, Y_pred)
corr = np.corrcoef(df["HoursSpent_num"], df["MH_Average"])[0, 1]

print("Korelasi (r):", corr)
print("R²:", r_sq)
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

plt.figure(figsize=(8,6))
sns.scatterplot(x=df["HoursSpent_num"], y=df["MH_Average"])
plt.plot(df["HoursSpent_num"], Y_pred, linewidth=2)
plt.xlabel("Total Hours Spent (numeric)")
plt.ylabel("Average Mental Health Score")
plt.title("Scatter Plot + Regression Line\nJam Penggunaan vs Mental Health")
plt.show()

df["SocialMediaPlatforms"] = df["SocialMediaPlatforms"].str.replace(" ", "")
df["SocialMediaPlatforms"] = df["SocialMediaPlatforms"].str.split(",")

mlb = MultiLabelBinarizer()
platform_dummies = pd.DataFrame(mlb.fit_transform(df["SocialMediaPlatforms"]),
                                columns=mlb.classes_,
                                index=df.index)

data_reg = pd.concat([df["MH_Average"], platform_dummies], axis=1)

results = {}

for platform in platform_dummies.columns:
    X_p = platform_dummies[[platform]]
    Y_p = df["MH_Average"]

    model_p = LinearRegression()
    model_p.fit(X_p, Y_p)
    Y_pred_p = model_p.predict(X_p)

    r2_p = r2_score(Y_p, Y_pred_p)

    results[platform] = {
        "slope": model_p.coef_[0],
        "intercept": model_p.intercept_,
        "R²": r2_p
    }

# Print hasil regresi per platform
for p, info in results.items():
    print(f"\n📌 Platform: {p}")
    print(f"   Slope        : {info['slope']}")
    print(f"   Intercept    : {info['intercept']}")
    print(f"   R²           : {info['R²']}")
