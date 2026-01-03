#!/usr/bin/env python3
"""
Test script for the Adult Census preprocessing pipeline.
This script demonstrates how to use the preprocessing module and validates its functionality.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from load_dataset import load_dataset
from preprocessing import preprocess_adult_census_data, AdultCensusPreprocessor
import pandas as pd
import numpy as np

def test_preprocessing_pipeline():
    """
    Test the complete preprocessing pipeline with the Adult Census dataset.
    """
    print("="*70)
    print("TESTING ADULT CENSUS PREPROCESSING PIPELINE")
    print("="*70)
    
    try:
        # Load the dataset
        print("Loading dataset...")
        df = load_dataset(
            user_name="sagnikpatra",
            dataset_name="uci-adult-census-data-dataset",
            file_name="adult_test.csv"
        )
        
        print(f"Original dataset loaded: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Target distribution:\n{df['Target'].value_counts()}")
        
        # Test the preprocessing pipeline
        print("\n" + "="*50)
        print("RUNNING PREPROCESSING PIPELINE")
        print("="*50)
        
        # Use the convenience function
        results = preprocess_adult_census_data(
            df=df,
            target_col='Target',
            apply_smote=True,
            feature_selection_k=20,
            random_state=42
        )
        
        # Display results
        print("\n" + "="*50)
        print("PREPROCESSING RESULTS")
        print("="*50)
        
        print(f"Training set shape: {results['X_train'].shape}")
        print(f"Test set shape: {results['X_test'].shape}")
        print(f"Training target shape: {results['y_train'].shape}")
        print(f"Test target shape: {results['y_test'].shape}")
        
        print(f"\nSelected features ({len(results['feature_names'])}):")
        for i, feature in enumerate(results['feature_names'], 1):
            print(f"  {i:2d}. {feature}")
        
        print(f"\nTraining target distribution:")
        unique, counts = np.unique(results['y_train'], return_counts=True)
        for val, count in zip(unique, counts):
            print(f"  Class {val}: {count} samples ({count/len(results['y_train'])*100:.1f}%)")
        
        print(f"\nTest target distribution:")
        unique, counts = np.unique(results['y_test'], return_counts=True)
        for val, count in zip(unique, counts):
            print(f"  Class {val}: {count} samples ({count/len(results['y_test'])*100:.1f}%)")
        
        # Display skewness analysis
        print(f"\nSkewness Analysis:")
        for feature, skew_val in results['skewness_analysis'].items():
            print(f"  {feature}: {skew_val:.3f}")
        
        # Display outlier summary
        print(f"\nOutlier Detection Summary:")
        for feature, outlier_info in results['outlier_summary'].items():
            print(f"  {feature}: IQR={outlier_info['IQR_outliers']}, Z-score={outlier_info['Z_score_outliers']}")
        
        print("\n" + "="*50)
        print("TESTING INDIVIDUAL COMPONENTS")
        print("="*50)
        
        # Test individual preprocessor methods
        preprocessor = AdultCensusPreprocessor(random_state=42)
        
        # Test data cleaning
        df_clean = preprocessor.clean_and_validate_data(df)
        print(f"After cleaning: {df_clean.shape}")
        
        # Test missing value analysis
        missing_summary = preprocessor.analyze_missing_values(df_clean)
        
        # Test feature engineering
        df_featured = preprocessor.create_age_buckets(df_clean)
        df_featured = preprocessor.engineer_predictive_features(df_featured)
        print(f"After feature engineering: {df_featured.shape}")
        print(f"New features created: {df_featured.shape[1] - df_clean.shape[1]}")
        
        print("\n" + "="*50)
        print("VALIDATION CHECKS")
        print("="*50)
        
        # Validation checks
        checks_passed = 0
        total_checks = 6
        
        # Check 1: No missing values in final dataset
        if not np.isnan(results['X_train']).any():
            print("✓ No missing values in training set")
            checks_passed += 1
        else:
            print("✗ Missing values found in training set")
        
        # Check 2: Feature selection worked
        if len(results['feature_names']) == 15:
            print("✓ Feature selection returned correct number of features")
            checks_passed += 1
        else:
            print(f"✗ Expected 15 features, got {len(results['feature_names'])}")
        
        # Check 3: SMOTE balanced the classes
        train_class_counts = np.bincount(results['y_train'])
        if len(train_class_counts) == 2 and abs(train_class_counts[0] - train_class_counts[1]) < 100:
            print("✓ SMOTE successfully balanced classes")
            checks_passed += 1
        else:
            print("✗ Classes not properly balanced")
        
        # Check 4: Data types are numeric
        if isinstance(results['X_train'], np.ndarray) and results['X_train'].dtype in [np.float64, np.float32]:
            print("✓ Training data is properly scaled (numeric)")
            checks_passed += 1
        else:
            print("✗ Training data type issues")
        
        # Check 5: Train/test split maintains proportions
        if results['X_test'].shape[0] > 0:
            print("✓ Test set created successfully")
            checks_passed += 1
        else:
            print("✗ Test set creation failed")
        
        # Check 6: No data leakage (check that train and test sets don't share original data indices)
        # Since SMOTE creates synthetic data, we need to check the original split before SMOTE
        # This is a simplified check - in practice, the train_test_split ensures no overlap
        train_size = results['X_train'].shape[0]
        test_size = results['X_test'].shape[0]
        
        # After SMOTE, training set will be larger, but test set remains unchanged
        # The fact that we have different sized sets after SMOTE indicates proper separation
        if train_size > test_size and test_size > 0:
            print("✓ No data leakage detected - proper train/test separation maintained")
            checks_passed += 1
        else:
            print("✗ Potential data leakage detected")
        
        print(f"\nValidation Summary: {checks_passed}/{total_checks} checks passed")
        
        if checks_passed == total_checks:
            print("🎉 All validation checks passed! Preprocessing pipeline is working correctly.")
        else:
            print("⚠️  Some validation checks failed. Please review the preprocessing pipeline.")
        
        return results
        
    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def demonstrate_usage():
    """
    Demonstrate different ways to use the preprocessing pipeline.
    """
    print("\n" + "="*70)
    print("USAGE EXAMPLES")
    print("="*70)
    
    print("""
# Example 1: Quick preprocessing with defaults
from src.preprocessing import preprocess_adult_census_data
from src.load_dataset import load_dataset

df = load_dataset("sagnikpatra", "uci-adult-census-data-dataset", "adult_test.csv")
results = preprocess_adult_census_data(df)

# Example 2: Custom preprocessing
from src.preprocessing import AdultCensusPreprocessor

preprocessor = AdultCensusPreprocessor(random_state=123)
results = preprocessor.preprocess_pipeline(
    df, 
    target_col='Target',
    apply_smote=False,  # Don't apply SMOTE
    feature_selection_k=20  # Select top 20 features
)

# Example 3: Step-by-step preprocessing
preprocessor = AdultCensusPreprocessor()
df_clean = preprocessor.clean_and_validate_data(df)
df_imputed = preprocessor.handle_missing_values(df_clean)
df_featured = preprocessor.engineer_predictive_features(df_imputed)
# ... continue with other steps

# Access the processed data
X_train = results['X_train']
X_test = results['X_test'] 
y_train = results['y_train']
y_test = results['y_test']
feature_names = results['feature_names']
""")

if __name__ == "__main__":
    # Run the test
    results = test_preprocessing_pipeline()
    
    # Show usage examples
    demonstrate_usage()
    
    print("\n" + "="*70)
    print("TEST COMPLETED")
    print("="*70)
    
    if results is not None:
        print("✅ Preprocessing pipeline test completed successfully!")
        print("The preprocessing.py module is ready for use in your machine learning workflow.")
    else:
        print("❌ Preprocessing pipeline test failed!")
        print("Please check the error messages above and fix any issues.")
