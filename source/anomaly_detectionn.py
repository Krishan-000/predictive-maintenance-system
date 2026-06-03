# src/anomaly_detection.py

from sklearn.ensemble import IsolationForest
import pandas as pd

df = pd.read_csv(
    "../data/predictive_maintenance.csv"
)

numeric_df = df.select_dtypes(
    include=['number']
)

model = IsolationForest()

model.fit(numeric_df)

df['anomaly'] = model.predict(
    numeric_df
)

print(
    df['anomaly'].value_counts()
)