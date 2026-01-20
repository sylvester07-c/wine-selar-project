"""
Script to train all models and save them
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_wine_data, split_data
from src.preprocessor import scale_features
from src.models import train_all_models
import joblib
import numpy as np


def main():
    print("="*60)
    print("TRAINING WINE CLASSIFICATION MODELS")
    print("="*60)
    
    # Load data
    print("\n1. Loading wine dataset...")
    wine, df, X, y = load_wine_data()
    print("   ✓ Dataset loaded successfully")
    
    # Split data
    print("\n2. Splitting data (80-20 train-test split)...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"   ✓ Training samples: {X_train.shape[0]}")
    print(f"   ✓ Testing samples: {X_test.shape[0]}")
    
    # Scale features
    print("\n3. Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    print("   ✓ Features scaled successfully")
    
    # Train models
    print("\n4. Training models...")
    models = train_all_models(
        X_train, X_test, y_train,
        X_train_scaled, X_test_scaled
    )
    print("   ✓ All models trained successfully")
    
    # Create directories if they don't exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    # Save models
    print("\n5. Saving models...")
    joblib.dump(models['Logistic Regression']['model'], 'models/logistic_regression.pkl')
    joblib.dump(models['Decision Tree']['model'], 'models/decision_tree.pkl')
    joblib.dump(models['SVM']['model'], 'models/svm.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("   ✓ Models saved to models/")
    
    # Save processed data
    print("\n6. Saving processed data...")
    np.save('data/processed/X_train.npy', X_train)
    np.save('data/processed/X_test.npy', X_test)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/y_test.npy', y_test)
    np.save('data/processed/X_train_scaled.npy', X_train_scaled)
    np.save('data/processed/X_test_scaled.npy', X_test_scaled)
    print("   ✓ Data saved to data/processed/")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()