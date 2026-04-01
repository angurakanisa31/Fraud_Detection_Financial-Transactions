import pandas as pd

def load_data():
    df = pd.read_csv("data\creditcard.csv")

    # Remove missing values
    df = df.dropna()

    # Normalize Amount
    df['Amount'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()

    return df