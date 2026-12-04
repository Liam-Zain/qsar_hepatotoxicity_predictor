import pandas as pd

# Loads the dataset from a CSV file
def load_dataset(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    print(f"Tox Khan dataset loaded successfully: {len(df)} molecules")
    return df

# Splits the dataset into features (X) and target (y)
def split_data(df: pd.DataFrame):
    X = df["SMILES"].values
    y = df["Target"].values
    return X, y