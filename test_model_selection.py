#!/usr/bin/env python3
"""
Test script for the Adult Census model selection pipeline.
This script demonstrates how to use the model selection module with preprocessed data.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from load_dataset import load_dataset
from preprocessing import preprocess_adult_census_data
from model_selection import select_best_model, ModelSelector
import pandas as pd
import numpy as np

def test_model_selection_pipeline():
    """
    Test the complete model selection pipeline with preprocessed Adult Census data.
    """
    print("="*70)
    print("TESTING ADULT CENSUS MODEL SELECTION PIPELINE")
    print("="*70)
    
    try:
        # Step 1: Load and preprocess data
        print("Loading and preprocessing dataset...")
        df = load_dataset(
            user_name="sagnikpatra",
            dataset_name="uci-adult-census-data-dataset",
            file_name="adult_test.csv"
        )
        
        # Preprocess the data
        preprocessing_results = preprocess_adult_census_data(
            df=df,
            target_col='Target',
            apply_smote=True,
            feature_selection_k=25,
            random_state=42
        )
        
        print(f"Preprocessed data shapes:")
        print(f"  X_train: {preprocessing_results['X_train'].shape}")
        print(f"  X_test: {preprocessing_results['X_test'].shape}")
        print(f"  y_train: {preprocessing_results['y_train'].shape}")
        print(f"  y_test: {preprocessing_results['y_test'].shape}")
        
        # Step 2: Test model selection pipeline
        print("\n" + "="*50)
        print("RUNNING MODEL SELECTION PIPELINE")
        print("="*50)
        
        # Use the convenience function for quick model selection
        model_results = select_best_model(
            X_train=preprocessing_results['X_train'],
            X_test=preprocessing_results['X_test'],
            y_train=preprocessing_results['y_train'],
            y_test=preprocessing_results['y_test'],
            cv_folds=3,  # Reduced for faster testing
            scoring='roc_auc',
            perform_grid_search=True,
            plot_results=False,  # Disable plots for testing
            random_state=42
        )
        
        # Display results
        print("\n" + "="*50)
        print("MODEL SELECTION RESULTS")
        print("="*50)
        
        print(f"Best Model: {model_results['best_model_name']}")
        print(f"Best Model Type: {type(model_results['best_model']).__name__}")
        
        # Display CV results
        print(f"\nCross-Validation Results:")
        for model_name, cv_result in model_results['cv_results'].items():
            print(f"  {model_name}: {cv_result['mean']:.4f} (+/- {cv_result['std']*2:.4f})")
        
        # Display grid search results
        if model_results['grid_search_results']:
            print(f"\nGrid Search Results:")
            for model_name, gs_result in model_results['grid_search_results'].items():
                print(f"  {model_name}: {gs_result.best_score_:.4f}")
                print(f"    Best params: {gs_result.best_params_}")
        
        # Display test results
        if model_results['test_results']:
            print(f"\nTest Set Performance:")
            for model_name, test_result in model_results['test_results'].items():
                print(f"  {model_name}:")
                print(f"    Accuracy: {test_result['accuracy']:.4f}")
                if test_result['roc_auc'] is not None:
                    print(f"    ROC-AUC: {test_result['roc_auc']:.4f}")
        
        print("\n" + "="*50)
        print("TESTING INDIVIDUAL COMPONENTS")
        print("="*50)
        
        # Test individual model selector methods
        selector = ModelSelector(cv_folds=3, scoring='roc_auc', random_state=42)
        
        # Test model definition
        models = selector.define_models_and_params()
        print(f"Defined models: {list(models.keys())}")
        
        # Test cross-validation only
        cv_results = selector.perform_cross_validation(
            preprocessing_results['X_train'], 
            preprocessing_results['y_train']
        )
        print(f"CV completed for {len(cv_results)} models")
        
        print("\n" + "="*50)
        print("VALIDATION CHECKS")
        print("="*50)
        
        # Validation checks
        checks_passed = 0
        total_checks = 5
        
        # Check 1: Best model exists
        if model_results['best_model'] is not None:
            print("✓ Best model successfully identified")
            checks_passed += 1
        else:
            print("✗ No best model identified")
        
        # Check 2: CV results exist for all models
        if len(model_results['cv_results']) == len(models):
            print("✓ Cross-validation completed for all models")
            checks_passed += 1
        else:
            print("✗ Cross-validation incomplete")
        
        # Check 3: Grid search results exist
        if model_results['grid_search_results'] and len(model_results['grid_search_results']) > 0:
            print("✓ Grid search completed successfully")
            checks_passed += 1
        else:
            print("✗ Grid search failed or not performed")
        
        # Check 4: Test evaluation completed
        if model_results['test_results'] and len(model_results['test_results']) > 0:
            print("✓ Test set evaluation completed")
            checks_passed += 1
        else:
            print("✗ Test set evaluation failed")
        
        # Check 5: Best model can make predictions
        try:
            test_prediction = model_results['best_model'].predict(preprocessing_results['X_test'][:5])
            if len(test_prediction) == 5:
                print("✓ Best model can make predictions")
                checks_passed += 1
            else:
                print("✗ Best model prediction failed")
        except Exception as e:
            print(f"✗ Best model prediction error: {str(e)}")
        
        print(f"\nValidation Summary: {checks_passed}/{total_checks} checks passed")
        
        if checks_passed == total_checks:
            print("🎉 All validation checks passed! Model selection pipeline is working correctly.")
        else:
            print("⚠️  Some validation checks failed. Please review the model selection pipeline.")
        
        return model_results
        
    except Exception as e:
        print(f"❌ Error during model selection: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def demonstrate_advanced_usage():
    """
    Demonstrate advanced model selection features.
    """
    print("\n" + "="*70)
    print("ADVANCED USAGE EXAMPLES")
    print("="*70)
    
    print("""
# Example 1: Custom scoring metric
from src.model_selection import select_best_model

model_results = select_best_model(
    X_train, X_test, y_train, y_test,
    cv_folds=10,
    scoring='f1',  # Use F1 score instead of ROC-AUC
    perform_grid_search=True
)

# Example 2: Custom models with ModelSelector class
from sklearn.ensemble import ExtraTreesClassifier
from src.model_selection import ModelSelector

selector = ModelSelector(cv_folds=5, scoring='accuracy')

# Add custom model
custom_models = {
    'Extra Trees': {
        'model': ExtraTreesClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5, 10]
        }
    }
}

selector.models.update(custom_models)
results = selector.full_model_selection_pipeline(X_train, X_test, y_train, y_test)

# Example 3: Step-by-step model selection
selector = ModelSelector()
selector.define_models_and_params()
cv_results = selector.perform_cross_validation(X_train, y_train)
grid_results = selector.perform_grid_search(X_train, y_train)
test_results = selector.evaluate_best_models(X_train, X_test, y_train, y_test)

# Example 4: Quick CV-only evaluation (no grid search)
quick_results = select_best_model(
    X_train, X_test, y_train, y_test,
    perform_grid_search=False,  # Skip grid search for speed
    plot_results=False
)
""")

if __name__ == "__main__":
    # Run the test
    results = test_model_selection_pipeline()
    
    # Show advanced usage examples
    demonstrate_advanced_usage()
    
    print("\n" + "="*70)
    print("TEST COMPLETED")
    print("="*70)
    
    if results is not None:
        print("✅ Model selection pipeline test completed successfully!")
        print("The model_selection.py module is ready for use in your machine learning workflow.")
        print(f"Best model identified: {results['best_model_name']}")
    else:
        print("❌ Model selection pipeline test failed!")
        print("Please check the error messages above and fix any issues.")
