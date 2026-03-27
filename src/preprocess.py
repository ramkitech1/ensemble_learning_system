import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def preprocess_data(path):
    df = pd.read_csv(path)

   
    df.fillna(df.mean(numeric_only=True), inplace=True)

    
    le = LabelEncoder()
    df['EmploymentStatus'] = le.fit_transform(df['EmploymentStatus'])

    joblib.dump(le, "models/label_encoder.pkl")

    X = df.drop("LoanApproved", axis=1)
    y = df["LoanApproved"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)