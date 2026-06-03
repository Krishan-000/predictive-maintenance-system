# src/feature_importance.py

import pandas as pd
import matplotlib.pyplot as plt
import joblib

model = joblib.load("../models/model.pkl")

features = [
    'Type',
    'Air Temperature',
    'Process Temperature',
    'RPM',
    'Torque',
    'Tool Wear'
]

importance = model.feature_importances_

df = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

df.sort_values(
    by='Importance',
    ascending=False,
    inplace=True
)

print(df)

plt.barh(
    df['Feature'],
    df['Importance']
)

plt.show()