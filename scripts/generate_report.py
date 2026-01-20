"""
Script to generate comprehensive project report
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_wine_data
import pandas as pd
from datetime import datetime


def main():
    print("="*60)
    print("GENERATING PROJECT REPORT")
    print("="*60)
    
    # Load data
    wine, df, _, _ = load_wine_data()
    
    # Load comparison results
    comparison_df = pd.read_csv('results/comparison/model_metrics.csv')
    
    # Create report
    report = []
    report.append("WINE CULTIVAR CLASSIFICATION PROJECT")
    report.append("="*60)
    report.append(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    report.append("1. DATASET SUMMARY")
    report.append("-"*60)
    report.append(f"Total Samples: {len(df)}")
    report.append(f"Number of Features: {len(wine.feature_names)}")
    report.append(f"Number of Classes: {len(wine.target_names)}")
    report.append(f"Classes: {', '.join(wine.target_names)}")
    report.append("")
    report.append("Class Distribution:")
    for cultivar, count in df['cultivar_name'].value_counts().items():
        report.append(f"  - {cultivar}: {count} samples ({count/len(df)*100:.1f}%)")
    report.append("")
    
    report.append("2. FEATURE INFORMATION")
    report.append("-"*60)
    for i, feature in enumerate(wine.feature_names, 1):
        report.append(f"  {i}. {feature}")
    report.append("")
    
    report.append("3. MODEL PERFORMANCE COMPARISON")
    report.append("-"*60)
    report.append(comparison_df.to_string(index=False))
    report.append("")
    
    report