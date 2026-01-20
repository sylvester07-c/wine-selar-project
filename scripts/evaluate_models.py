"""
Script to evaluate all saved models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_wine_data
from src.evaluator import (
    compare_models,
    print_detailed_evaluation,
    generate_classification_report,
    create_confusion_matrix
)
from src.visualizer import (
    plot_model_comparison,
    plot_confusion_matrices,
    plot_feature_importance
)
import joblib
import numpy as np
import pandas as pd


def main():
    print("="*60)
    print("EVALUATING WINE CLASSIFICATION MODELS")
    print("="*60)
    
    # Load wine data for target names
    wine, df, _, _ = load_wine_data()
    
    # Load processed data
    print("\n1. Loading processed data...")
    X_test = np.load('data/processed/X_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    X_test_scaled = np.load('data/processed/X_test_scaled.npy')
    print("   ✓ Data loaded successfully")
    
    # Load models
    print("\n2. Loading trained models...")
    lr_model = joblib.load('models/logistic_regression.pkl')
    dt_model = joblib.load('models/decision_tree.pkl')
    svm_model = joblib.load('models/svm.pkl')
    print("   ✓ Models loaded successfully")
    
    # Make predictions
    print("\n3. Making predictions...")
    lr_pred = lr_model.predict(X_test_scaled)
    dt_pred = dt_model.predict(X_test)
    svm_pred = svm_model.predict(X_test_scaled)
    print("   ✓ Predictions completed")
    
    # Create models dictionary
    models = {
        'Logistic Regression': {'predictions': lr_pred, 'model': lr_model},
        'Decision Tree': {'predictions': dt_pred, 'model': dt_model},
        'SVM': {'predictions': svm_pred, 'model': svm_model}
    }
    
    # Evaluate each model
    print("\n4. Evaluating models...")
    print()
    for model_name, model_info in models.items():
        print_detailed_evaluation(
            y_test,
            model_info['predictions'],
            wine.target_names,
            model_name
        )
    
    # Compare models
    print("\n5. Comparing models...")
    comparison_df = compare_models(models, y_test, wine.target_names)
    print("\n" + comparison_df.to_string(index=False))
    
    # Create directories
    os.makedirs('results/comparison', exist_ok=True)
    os.makedirs('results/confusion_matrices', exist_ok=True)
    os.makedirs('plots/feature_importance', exist_ok=True)
    
    # Save comparison
    comparison_df.to_csv('results/comparison/model_metrics.csv', index=False)
    print("\n   ✓ Comparison saved to results/comparison/model_metrics.csv")
    
    # Save classification reports
    os.makedirs('results/classification_reports', exist_ok=True)
    for model_name, model_info in models.items():
        report = generate_classification_report(
            y_test,
            model_info['predictions'],
            wine.target_names
        )
        filename = model_name.lower().replace(' ', '_')
        with open(f'results/classification_reports/{filename}_report.txt', 'w') as f:
            f.write(f"{model_name} Classification Report\n")
            f.write("="*60 + "\n")
            f.write(report)
    print("   ✓ Classification reports saved to results/classification_reports/")
    
    # Plot comparison
    print("\n6. Generating visualizations...")
    plot_model_comparison(
        comparison_df,
        save_path='results/comparison/accuracy_comparison.png'
    )
    
    # Plot confusion matrices
    plot_confusion_matrices(
        models,
        y_test,
        wine.target_names,
        save_path='results/confusion_matrices/all_models_cm.png'
    )
    
    # Plot feature importance for Decision Tree
    plot_feature_importance(
        dt_model,
        wine.feature_names,
        save_path='plots/feature_importance/dt_feature_importance.png'
    )
    print("   ✓ Visualizations saved")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nBest Model: {comparison_df.iloc[0]['Model']}")
    print(f"Best Accuracy: {comparison_df.iloc[0]['Accuracy']:.4f}")


if __name__ == "__main__":
    main()