import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pickle

def train_model():
    # Load dataset
    df = pd.read_csv("data/creditcard.csv")

    # Features & Target
    X = df[['Amount', 'Time']]
    y = df['Class']

    # Handle imbalanced data
    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X, y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("✅ Model trained and saved as model.pkl")


def predict(model, data):
    return model.predict(data)


# Run training
if __name__ == "__main__":
    train_model()