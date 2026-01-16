import pandas as pd
import joblib

pipeline = joblib.load(r"anaconda_projects\db\pkl\preprocessing.pkl")
model = joblib.load(r"anaconda_projects\db\pkl\credit_model.pkl")
threshold = joblib.load(r"anaconda_projects\db\pkl\threshold.pkl")


a = input("Enter file path: ")
df = pd.read_csv(a)
X = pipeline.transform(df)

pd_vals = model.predict_proba(X)[:, 1]

df["pd"] = pd_vals
df["predicted_default"] = (pd_vals >= threshold).astype(int)

df.to_csv("anaconda_projects/db/data_files/model_predicted.csv", index=False)
