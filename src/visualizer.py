"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_class_distribution(df, save_path=None):
    """
    Plot class distribution
    
    Args:
        df: DataFrame with cultivar_name column
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar plot
    df['cultivar_name'].value_counts().plot(
        kind='bar', 
        ax=axes[0],
        color=['#FF6B6B', '#4ECDC4', '#45B7D1']
    )
    axes[0].set_title('Distribution of Wine Cultivars', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Cultivar')
    axes[0].set_ylabel('Count')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Pie chart
    df['cultivar_name'].value_counts().plot(
        kind='pie',
        ax=axes[1],
        autopct='%1.1f%%',
        colors=['#FF6B6B', '#4ECDC4', '#45B7D1']
    )
    axes[1].set_title('Percentage Distribution', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_correlation_heatmap(df, save_path=None):
    """
    Plot feature correlation heatmap
    
    Args:
        df: DataFrame with features
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(14, 10))
    
    # Remove target columns for correlation
    feature_cols = [col for col in df.columns if col not in ['target', 'cultivar_name']]
    correlation_matrix = df[feature_cols].corr()
    
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrices(models_dict, y_test, target_names, save_path=None):
    """
    Plot confusion matrices for all models
    
    Args:
        models_dict: Dictionary of models and predictions
        y_test: True labels
        target_names: Class names
        save_path: Path to save figure (optional)
    """
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, model_info) in enumerate(models_dict.items()):
        y_pred = model_info['predictions']
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            ax=axes[idx],
            xticklabels=target_names,
            yticklabels=target_names
        )
        axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_model_comparison(comparison_df, save_path=None):
    """
    Plot model performance comparison
    
    Args:
        comparison_df: DataFrame with model comparison results
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = plt.bar(comparison_df['Model'], comparison_df['Accuracy'], color=colors)
    
    plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.ylim([0, 1.1])
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2., 
            height,
            f'{height:.4f}',
            ha='center', 
            va='bottom',
            fontsize=11,
            fontweight='bold'
        )
    
    plt.xticks(rotation=15)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    """
    Plot feature importance for tree-based models
    
    Args:
        model: Trained model with feature_importances_
        feature_names: List of feature names
        top_n: Number of top features to show
        save_path: Path to save figure (optional)
    """
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    plt.barh(
        importance_df['Feature'][:top_n],
        importance_df['Importance'][:top_n],
        color='#4ECDC4'
    )
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return importance_df