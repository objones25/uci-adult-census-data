#!/usr/bin/env python3
"""
Main implementation for UCI Adult Census Income Classification.
This script provides a complete end-to-end pipeline from data loading to model training
using the optimal parameters and features identified through preprocessing and model selection.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import pickle
import os

from load_dataset import load_dataset
from preprocessing import preprocess_adult_census_data
from model_selection import select_best_model

# Optimal model configuration based on grid search results
# Updated after adding interaction features (Occupation×Education, Age×Occupation,
# Workclass×Occupation, Marital_Status×Age)
OPTIMAL_MODEL_CONFIG = {
    'model_type': 'Gradient Boosting',
    'parameters': {
        'learning_rate': 0.2,
        'max_depth': 5,
        'min_samples_leaf': 4,
        'min_samples_split': 10,
        'n_estimators': 200,
        'random_state': 42
    }
}

# Optimal preprocessing configuration
# feature_selection_k increased to 20 to include interaction features
OPTIMAL_PREPROCESSING_CONFIG = {
    'target_col': 'Target',
    'apply_smote': True,
    'feature_selection_k': 20,
    'random_state': 42
}

def load_and_preprocess_data():
    """
    Load the UCI Adult Census dataset and apply optimal preprocessing.
    """
    print("="*70)
    print("LOADING AND PREPROCESSING UCI ADULT CENSUS DATA")
    print("="*70)
    
    # Load dataset
    print("Loading dataset from Kaggle...")
    df = load_dataset(
        user_name="sagnikpatra",
        dataset_name="uci-adult-census-data-dataset",
        file_name="adult_test.csv"
    )
    
    print(f"Original dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['Target'].value_counts()}")
    
    # Apply optimal preprocessing
    print("\nApplying optimal preprocessing pipeline...")
    preprocessing_results = preprocess_adult_census_data(**OPTIMAL_PREPROCESSING_CONFIG, df=df)
    
    print(f"\nPreprocessing completed successfully!")
    print(f"Training set shape: {preprocessing_results['X_train'].shape}")
    print(f"Test set shape: {preprocessing_results['X_test'].shape}")
    print(f"Selected features: {len(preprocessing_results['feature_names'])}")
    
    return preprocessing_results

def train_optimal_model(X_train, y_train, save_model=True):
    """
    Train the optimal model using the best parameters found through grid search.
    """
    print("\n" + "="*70)
    print("TRAINING OPTIMAL MODEL")
    print("="*70)
    
    from sklearn.ensemble import GradientBoostingClassifier
    
    # Create model with optimal parameters
    optimal_model = GradientBoostingClassifier(**OPTIMAL_MODEL_CONFIG['parameters'])
    
    print(f"Training {OPTIMAL_MODEL_CONFIG['model_type']} with optimal parameters:")
    for param, value in OPTIMAL_MODEL_CONFIG['parameters'].items():
        print(f"  {param}: {value}")
    
    # Train the model
    start_time = datetime.now()
    optimal_model.fit(X_train, y_train)
    training_time = datetime.now() - start_time
    
    print(f"\nModel training completed in {training_time.total_seconds():.1f} seconds")
    
    # Save the model if requested
    if save_model:
        model_path = "models/optimal_adult_census_model.pkl"
        os.makedirs("models", exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(optimal_model, f)
        
        print(f"Model saved to: {model_path}")
    
    return optimal_model

def evaluate_model_performance(model, X_test, y_test, feature_names):
    """
    Evaluate the trained model on the test set and provide comprehensive metrics.
    """
    print("\n" + "="*70)
    print("MODEL PERFORMANCE EVALUATION")
    print("="*70)
    
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
    import matplotlib.pyplot as plt
    
    # Convert y_test to numeric if needed
    if y_test.dtype == 'object':
        y_test_numeric = y_test.map({
            '<=50K': 0, '>50K': 1, 
            '<=50K.': 0, '>50K.': 1,
            ' <=50K': 0, ' >50K': 1,
            ' <=50K.': 0, ' >50K.': 1
        })
    else:
        y_test_numeric = y_test
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_numeric, y_pred)
    roc_auc = roc_auc_score(y_test_numeric, y_pred_proba)
    
    print(f"Test Set Performance:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test_numeric, y_pred, target_names=['<=50K', '>50K']))
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test_numeric, y_pred)
    print(cm)
    
    # Feature importance analysis
    if hasattr(model, 'feature_importances_'):
        print(f"\nTop 10 Most Important Features:")
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            print(f"  {i:2d}. {row['feature']}: {row['importance']:.4f}")
    
    return {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_test_numeric, y_pred, output_dict=True),
        'feature_importance': feature_importance if hasattr(model, 'feature_importances_') else None
    }

def save_results_summary(preprocessing_results, model_results, evaluation_results):
    """
    Save a comprehensive summary of the entire pipeline results.
    """
    print("\n" + "="*70)
    print("SAVING RESULTS SUMMARY")
    print("="*70)
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    # Prepare summary data
    summary = {
        'timestamp': datetime.now().isoformat(),
        'dataset_info': {
            'original_shape': preprocessing_results['preprocessing_report']['original_shape'],
            'processed_shape': preprocessing_results['preprocessing_report']['processed_shape'],
            'features_added': preprocessing_results['preprocessing_report']['processed_shape'][1] - 
                            preprocessing_results['preprocessing_report']['original_shape'][1],
            'rows_removed': preprocessing_results['preprocessing_report']['original_shape'][0] - 
                          preprocessing_results['preprocessing_report']['processed_shape'][0]
        },
        'preprocessing': {
            'selected_features': preprocessing_results['feature_names'],
            'skewness_analysis': preprocessing_results['skewness_analysis'],
            'outlier_summary': {k: v for k, v in preprocessing_results['outlier_summary'].items()}
        },
        'model_performance': {
            'model_type': OPTIMAL_MODEL_CONFIG['model_type'],
            'parameters': OPTIMAL_MODEL_CONFIG['parameters'],
            'test_accuracy': evaluation_results['accuracy'],
            'test_roc_auc': evaluation_results['roc_auc'],
            'classification_report': evaluation_results['classification_report']
        }
    }
    
    # Save summary as JSON
    import json
    summary_path = "results/pipeline_summary.json"
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    # Recursively convert numpy types
    def recursive_convert(obj):
        if isinstance(obj, dict):
            return {k: recursive_convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [recursive_convert(v) for v in obj]
        else:
            return convert_numpy_types(obj)
    
    summary_clean = recursive_convert(summary)
    
    with open(summary_path, 'w') as f:
        json.dump(summary_clean, f, indent=2)
    
    print(f"Results summary saved to: {summary_path}")
    
    # Save feature importance if available
    if evaluation_results['feature_importance'] is not None:
        feature_importance_path = "results/feature_importance.csv"
        evaluation_results['feature_importance'].to_csv(feature_importance_path, index=False)
        print(f"Feature importance saved to: {feature_importance_path}")
    
    return summary_path

def main():
    """
    Main execution function that runs the complete pipeline.
    """
    print("UCI ADULT CENSUS INCOME CLASSIFICATION PIPELINE")
    print("=" * 70)
    print("Complete end-to-end machine learning pipeline")
    print("From data loading to model training with optimal parameters")
    print("=" * 70)
    
    start_time = datetime.now()
    
    try:
        # Step 1: Load and preprocess data
        preprocessing_results = load_and_preprocess_data()
        
        # Step 2: Train optimal model
        optimal_model = train_optimal_model(
            preprocessing_results['X_train'], 
            preprocessing_results['y_train'],
            save_model=True
        )
        
        # Step 3: Evaluate model performance
        evaluation_results = evaluate_model_performance(
            optimal_model,
            preprocessing_results['X_test'],
            preprocessing_results['y_test'],
            preprocessing_results['feature_names']
        )
        
        # Step 4: Save comprehensive results
        summary_path = save_results_summary(
            preprocessing_results, 
            OPTIMAL_MODEL_CONFIG, 
            evaluation_results
        )
        
        # Final summary
        total_time = datetime.now() - start_time
        
        print("\n" + "="*70)
        print("PIPELINE EXECUTION SUMMARY")
        print("="*70)
        
        print(f"Total execution time: {total_time.total_seconds():.1f} seconds")
        print(f"Best model: {OPTIMAL_MODEL_CONFIG['model_type']}")
        print(f"Test accuracy: {evaluation_results['accuracy']:.4f}")
        print(f"Test ROC-AUC: {evaluation_results['roc_auc']:.4f}")
        print(f"Features used: {len(preprocessing_results['feature_names'])}")
        print(f"Training samples: {preprocessing_results['X_train'].shape[0]:,}")
        print(f"Test samples: {preprocessing_results['X_test'].shape[0]:,}")
        
        print(f"\nFiles created:")
        print(f"  - Model: models/optimal_adult_census_model.pkl")
        print(f"  - Summary: {summary_path}")
        if evaluation_results['feature_importance'] is not None:
            print(f"  - Feature importance: results/feature_importance.csv")
        
        print(f"\n🎉 Pipeline completed successfully!")
        print(f"The trained model is ready for income classification predictions.")
        
        return {
            'model': optimal_model,
            'preprocessing_results': preprocessing_results,
            'evaluation_results': evaluation_results,
            'execution_time': total_time.total_seconds()
        }
        
    except Exception as e:
        print(f"\n❌ Pipeline execution failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def quick_prediction_example(model_path="models/optimal_adult_census_model.pkl"):
    """
    Example function showing how to use the trained model for predictions.
    """
    print("\n" + "="*70)
    print("PREDICTION EXAMPLE")
    print("="*70)
    
    try:
        # Load the trained model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print("Example: How to use the trained model for new predictions")
        print("""
# Load the trained model
import pickle
with open('models/optimal_adult_census_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Preprocess new data using the same pipeline
from src.preprocessing import preprocess_adult_census_data
new_data_processed = preprocess_adult_census_data(new_data)

# Make predictions
predictions = model.predict(new_data_processed['X_test'])
prediction_probabilities = model.predict_proba(new_data_processed['X_test'])

# Interpret results
# 0 = <=50K income, 1 = >50K income
""")
        
    except FileNotFoundError:
        print("Model file not found. Run the main pipeline first to train and save the model.")

if __name__ == "__main__":
    # Run the complete pipeline
    results = main()
    
    # Show prediction example
    if results is not None:
        quick_prediction_example()
    
    print("\n" + "="*70)
    print("EXECUTION COMPLETED")
    print("="*70)
