"""
Model evaluation utilities
"""

from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support
)
import pandas as pd
import numpy as np


def evaluate_model(y_true, y_pred, target_names, model_name="Model"):
    """
    Evaluate a single model
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Class names
        model_name: Name of the model
    
    Returns:
        dict: Evaluation metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    results = {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }
    
    return results


def generate_classification_report(y_true, y_pred, target_names):
    """
    Generate detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Class names
    
    Returns:
        str: Classification report
    """
    return classification_report(y_true, y_pred, target_names=target_names)


def create_confusion_matrix(y_true, y_pred):
    """
    Create confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        np.array: Confusion matrix
    """
    return confusion_matrix(y_true, y_pred)


def compare_models(models_dict, y_test, target_names):
    """
    Compare multiple models
    
    Args:
        models_dict: Dictionary of models and predictions
        y_test: True test labels
        target_names: Class names
    
    Returns:
        pd.DataFrame: Comparison results
    """
    results = []
    
    for model_name, model_info in models_dict.items():
        y_pred = model_info['predictions']
        metrics = evaluate_model(y_test, y_pred, target_names, model_name)
        results.append(metrics)
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('Accuracy', ascending=False)
    
    return df_results


def print_detailed_evaluation(y_test, y_pred, target_names, model_name):
    """
    Print detailed evaluation for a model
    
    Args:
        y_test: True labels
        y_pred: Predictions
        target_names: Class names
        model_name: Name of model
    """
    print("="*60)
    print(f"{model_name.upper()}")
    print("="*60)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\nClassification Report:")
    print(generate_classification_report(y_test, y_pred, target_names))
    print()