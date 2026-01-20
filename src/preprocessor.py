"""
Data preprocessing utilities
"""

from sklearn.preprocessing import StandardScaler
import numpy as np


class WinePreprocessor:
    """
    Preprocessor for wine dataset
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit_transform(self, X_train):
        """
        Fit scaler on training data and transform
        
        Args:
            X_train: Training features
        
        Returns:
            np.array: Scaled training features
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.is_fitted = True
        return X_train_scaled
    
    def transform(self, X_test):
        """
        Transform test data using fitted scaler
        
        Args:
            X_test: Test features
        
        Returns:
            np.array: Scaled test features
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        return self.scaler.transform(X_test)
    
    def get_scaler(self):
        """
        Get the fitted scaler object
        
        Returns:
            StandardScaler: Fitted scaler
        """
        return self.scaler


def scale_features(X_train, X_test):
    """
    Convenience function to scale features
    
    Args:
        X_train: Training features
        X_test: Test features
    
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    preprocessor = WinePreprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    return X_train_scaled, X_test_scaled, preprocessor.get_scaler()