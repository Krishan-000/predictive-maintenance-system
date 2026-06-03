import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

def load_data(filepath):

    df = pd.read_csv(filepath)

    print(df.head())

    df.drop(
        ['UDI',
        'Product ID',
        'TWF',
        'HDF',
        'PWF',
        'OSF',
        'RNF'],
        axis=1,
        inplace=True
    )


    encoder = LabelEncoder()

    df['Type'] = encoder.fit_transform(df['Type'])

    X = df.drop('Machine failure', axis=1)

    y = df['Machine failure']

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler




