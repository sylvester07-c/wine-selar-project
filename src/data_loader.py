"""
Data loading and splitting utilities
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd


def load_wine_data():
    """
    Load the wine dataset from scikit-learn
    
    Returns:
        tuple: (wine object, DataFrame, X, y)
    """
    wine = load_wine()
    
    # Create DataFrame for easier manipulation
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    df['cultivar_name'] = df['target'].map({
        0: wine.target_names[0],
        1: wine.target_names[1],
        2: wine.target_names[2]
    })
    
    X = wine.data
    y = wine.target
    
    return wine, df, X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        X: Features
        y: Target labels
        test_size: Proportion of test set (default: 0.2)
        random_state: Random seed (default: 42)
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )


def get_dataset_info(wine, df):
    """
    Print dataset information
    
    Args:
        wine: Wine dataset object
        df: DataFrame containing wine data
    """
    print("="*60)
    print("WINE DATASET INFORMATION")
    print("="*60)
    print(f"Number of samples: {wine.data.shape[0]}")
    print(f"Number of features: {wine.data.shape[1]}")
    print(f"Number of classes: {len(wine.target_names)}")
    print(f"Class names: {wine.target_names}")
    print("\nClass distribution:")
    print(df['cultivar_name'].value_counts())
    print("\nFeature names:")
    for i, feature in enumerate(wine.feature_names, 1):
        print(f"  {i}. {feature}")