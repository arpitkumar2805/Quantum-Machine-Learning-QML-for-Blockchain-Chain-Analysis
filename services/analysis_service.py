"""Service boundary around ml.analysis (dataset statistics & graphs)."""
from ml.analysis import analyze_blockchain_data


def analyze(df):
    return analyze_blockchain_data(df)
