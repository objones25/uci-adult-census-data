import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, precision_recall_curve
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ModelSelector:
    """
    Comprehensive model selection pipeline with cross-validation and grid search
    for the UCI Adult Census classification task.
    """
    
    def __init__(self, cv_folds=5, scoring='roc_auc', random_state=42, n_jobs=-1):
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.n_jobs = n_jobs  # Use all available cores
        self.models = {}
        self.best_models = {}
        self.cv_results = {}
        self.grid_search_results = {}
        
    def define_models_and_params(self):
        """
        Define models and their hyperparameter grids for grid search.
        """
        print("Defining models and parameter grids...")
        
        # Model definitions with parameter grids
        self.models = {
            'Logistic Regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            
            'Random Forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            
            # SVM removed - too slow for large datasets
            # 'SVM': {
            #     'model': SVC(random_state=self.random_state, probability=True),
            #     'params': {
            #         'C': [0.1, 1, 10, 100],
            #         'kernel': ['rbf', 'linear'],
            #         'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
            #     }
            # },
            
            'K-Nearest Neighbors': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9, 11],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan', 'minkowski']
                }
            },

            'XGBoost': {
                'model': XGBClassifier(
                    random_state=self.random_state,
                    eval_metric='logloss',
                    verbosity=0
                ),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_child_weight': [1, 3, 5],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            },

            'LightGBM': {
                'model': LGBMClassifier(
                    random_state=self.random_state,
                    verbosity=-1
                ),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7, -1],
                    'num_leaves': [31, 50, 100],
                    'min_child_samples': [10, 20, 30],
                    'subsample': [0.8, 1.0]
                }
            }
        }

        print(f"Defined {len(self.models)} models for evaluation")
        return self.models
    
    def perform_cross_validation(self, X, y):
        """
        Perform cross-validation on all models with default parameters.
        """
        print(f"\nPerforming {self.cv_folds}-fold cross-validation...")
        print("="*60)
        
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        
        for model_name, model_info in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            model = model_info['model']
            
            # Perform cross-validation
            cv_scores = cross_val_score(
                model, X, y, cv=cv, scoring=self.scoring, n_jobs=self.n_jobs
            )
            
            self.cv_results[model_name] = {
                'scores': cv_scores,
                'mean': cv_scores.mean(),
                'std': cv_scores.std(),
                'min': cv_scores.min(),
                'max': cv_scores.max()
            }
            
            print(f"  {self.scoring.upper()}: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"  Range: [{cv_scores.min():.4f}, {cv_scores.max():.4f}]")
        
        # Display CV results summary
        print(f"\n{'='*60}")
        print("CROSS-VALIDATION SUMMARY")
        print(f"{'='*60}")
        
        cv_summary = pd.DataFrame({
            'Model': list(self.cv_results.keys()),
            'Mean_Score': [results['mean'] for results in self.cv_results.values()],
            'Std_Score': [results['std'] for results in self.cv_results.values()],
            'Min_Score': [results['min'] for results in self.cv_results.values()],
            'Max_Score': [results['max'] for results in self.cv_results.values()]
        }).sort_values('Mean_Score', ascending=False)
        
        print(cv_summary.to_string(index=False, float_format='%.4f'))
        
        return self.cv_results
    
    def perform_grid_search(self, X, y):
        """
        Perform grid search with cross-validation for hyperparameter tuning.
        """
        print(f"\nPerforming Grid Search with {self.cv_folds}-fold CV...")
        print("="*60)
        
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        
        for model_name, model_info in self.models.items():
            print(f"\nGrid searching {model_name}...")
            
            model = model_info['model']
            param_grid = model_info['params']
            
            # Calculate total combinations
            total_combinations = 1
            for param_values in param_grid.values():
                total_combinations *= len(param_values)
            
            print(f"  Testing {total_combinations} parameter combinations...")
            
            # Perform grid search
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=cv,
                scoring=self.scoring,
                n_jobs=self.n_jobs,
                verbose=0,
                return_train_score=True
            )
            
            grid_search.fit(X, y)
            
            # Store results
            self.grid_search_results[model_name] = grid_search
            self.best_models[model_name] = grid_search.best_estimator_
            
            print(f"  Best {self.scoring.upper()}: {grid_search.best_score_:.4f}")
            print(f"  Best parameters: {grid_search.best_params_}")
            
        # Display grid search summary
        print(f"\n{'='*60}")
        print("GRID SEARCH SUMMARY")
        print(f"{'='*60}")
        
        grid_summary = pd.DataFrame({
            'Model': list(self.grid_search_results.keys()),
            'Best_Score': [gs.best_score_ for gs in self.grid_search_results.values()],
            'Best_Params': [str(gs.best_params_) for gs in self.grid_search_results.values()]
        }).sort_values('Best_Score', ascending=False)
        
        print(grid_summary.to_string(index=False, float_format='%.4f'))
        
        return self.grid_search_results
    
    def evaluate_best_models(self, X_train, X_test, y_train, y_test):
        """
        Evaluate the best models on the test set and provide detailed metrics.
        """
        print(f"\n{'='*60}")
        print("EVALUATING BEST MODELS ON TEST SET")
        print(f"{'='*60}")
        
        test_results = {}
        
        # Convert y_test to numeric for consistent evaluation
        if y_test.dtype == 'object':
            y_test_numeric = y_test.map({
                '<=50K': 0, '>50K': 1, 
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
        else:
            y_test_numeric = y_test
        
        for model_name, best_model in self.best_models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Make predictions
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
            
            # Calculate metrics using numeric targets
            accuracy = accuracy_score(y_test_numeric, y_pred)
            roc_auc = roc_auc_score(y_test_numeric, y_pred_proba) if y_pred_proba is not None else None
            
            test_results[model_name] = {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'classification_report': classification_report(y_test_numeric, y_pred, output_dict=True),
                'confusion_matrix': confusion_matrix(y_test_numeric, y_pred)
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            if roc_auc is not None:
                print(f"  ROC-AUC: {roc_auc:.4f}")
            
            # Print classification report
            print(f"\n  Classification Report:")
            print(classification_report(y_test_numeric, y_pred, target_names=['<=50K', '>50K']))
        
        return test_results
    
    def plot_model_comparison(self, save_path=None):
        """
        Create visualizations comparing model performance.
        """
        print("\nCreating model comparison plots...")
        
        # Prepare data for plotting
        model_names = list(self.cv_results.keys())
        cv_means = [self.cv_results[name]['mean'] for name in model_names]
        cv_stds = [self.cv_results[name]['std'] for name in model_names]
        
        if self.grid_search_results:
            grid_scores = [self.grid_search_results[name].best_score_ for name in model_names]
        else:
            grid_scores = None
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Cross-validation scores
        x_pos = np.arange(len(model_names))
        ax1.bar(x_pos, cv_means, yerr=cv_stds, capsize=5, alpha=0.7, color='skyblue')
        ax1.set_xlabel('Models')
        ax1.set_ylabel(f'{self.scoring.upper()} Score')
        ax1.set_title('Cross-Validation Performance')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (mean, std) in enumerate(zip(cv_means, cv_stds)):
            ax1.text(i, mean + std + 0.01, f'{mean:.3f}', ha='center', va='bottom')
        
        # Grid search vs CV comparison (if grid search was performed)
        if grid_scores:
            ax2.scatter(cv_means, grid_scores, s=100, alpha=0.7, color='coral')
            for i, name in enumerate(model_names):
                ax2.annotate(name, (cv_means[i], grid_scores[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
            
            # Add diagonal line for reference
            min_score = min(min(cv_means), min(grid_scores))
            max_score = max(max(cv_means), max(grid_scores))
            ax2.plot([min_score, max_score], [min_score, max_score], 'k--', alpha=0.5)
            
            ax2.set_xlabel(f'Cross-Validation {self.scoring.upper()}')
            ax2.set_ylabel(f'Grid Search Best {self.scoring.upper()}')
            ax2.set_title('CV vs Grid Search Performance')
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Grid Search\nNot Performed', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=14)
            ax2.set_title('Grid Search Results')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        plt.show()
        
        return fig
    
    def generate_model_selection_report(self):
        """
        Generate a comprehensive model selection report.
        """
        print(f"\n{'='*70}")
        print("MODEL SELECTION REPORT")
        print(f"{'='*70}")
        
        # Best model from CV
        if self.cv_results:
            best_cv_model = max(self.cv_results.items(), key=lambda x: x[1]['mean'])
            print(f"Best CV Model: {best_cv_model[0]} (Score: {best_cv_model[1]['mean']:.4f})")
        
        # Best model from Grid Search
        if self.grid_search_results:
            best_grid_model = max(self.grid_search_results.items(), key=lambda x: x[1].best_score_)
            print(f"Best Grid Search Model: {best_grid_model[0]} (Score: {best_grid_model[1].best_score_:.4f})")
            print(f"Best Parameters: {best_grid_model[1].best_params_}")
        
        # Model rankings
        if self.cv_results:
            print(f"\nModel Rankings (by CV {self.scoring.upper()}):")
            sorted_models = sorted(self.cv_results.items(), key=lambda x: x[1]['mean'], reverse=True)
            for i, (name, results) in enumerate(sorted_models, 1):
                print(f"  {i}. {name}: {results['mean']:.4f} (+/- {results['std']*2:.4f})")
        
        return {
            'cv_results': self.cv_results,
            'grid_search_results': self.grid_search_results,
            'best_models': self.best_models
        }
    
    def get_best_model(self):
        """
        Return the overall best performing model.
        """
        if not self.grid_search_results:
            if self.cv_results:
                best_model_name = max(self.cv_results.items(), key=lambda x: x[1]['mean'])[0]
                return self.models[best_model_name]['model'], best_model_name
            else:
                return None, None

        best_model_name = max(self.grid_search_results.items(), key=lambda x: x[1].best_score_)[0]
        return self.best_models[best_model_name], best_model_name

    def create_ensemble_models(self, X_train, y_train):
        """
        Create ensemble models (stacking and voting) using the best individual models.
        """
        print(f"\n{'='*60}")
        print("CREATING ENSEMBLE MODELS")
        print(f"{'='*60}")

        if not self.best_models:
            print("No best models available. Run grid search first.")
            return None

        # Select top 3 models for ensemble (excluding K-NN which can be slow)
        model_scores = {
            name: self.grid_search_results[name].best_score_
            for name in self.best_models.keys()
            if name != 'K-Nearest Neighbors'
        }
        top_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"Using top 3 models for ensemble: {[m[0] for m in top_models]}")

        # Create base estimators for stacking
        estimators = [(name, self.best_models[name]) for name, _ in top_models]

        # 1. Stacking Classifier with Logistic Regression as meta-learner
        print("\nCreating Stacking Classifier...")
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(random_state=self.random_state, max_iter=1000),
            cv=3,
            n_jobs=self.n_jobs,
            passthrough=False
        )
        stacking_clf.fit(X_train, y_train)
        self.best_models['Stacking Ensemble'] = stacking_clf
        print("  Stacking Classifier created and trained")

        # 2. Voting Classifier (soft voting for probability-based)
        print("\nCreating Voting Classifier...")
        voting_clf = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=self.n_jobs
        )
        voting_clf.fit(X_train, y_train)
        self.best_models['Voting Ensemble'] = voting_clf
        print("  Voting Classifier created and trained")

        return {
            'stacking': stacking_clf,
            'voting': voting_clf,
            'base_models': [m[0] for m in top_models]
        }

    def find_optimal_threshold(self, model, X_test, y_test, target_recall=0.75):
        """
        Find the optimal classification threshold to achieve a target recall for the positive class.

        Parameters:
        -----------
        model : trained classifier
            Model with predict_proba method
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        target_recall : float
            Target recall for the positive class (>50K)

        Returns:
        --------
        dict : Threshold analysis results
        """
        print(f"\n{'='*60}")
        print("THRESHOLD OPTIMIZATION")
        print(f"{'='*60}")

        # Convert y_test to numeric
        if y_test.dtype == 'object':
            y_test_numeric = y_test.map({
                '<=50K': 0, '>50K': 1,
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
        else:
            y_test_numeric = y_test

        # Get probability predictions
        y_proba = model.predict_proba(X_test)[:, 1]

        # Calculate precision-recall curve
        precisions, recalls, thresholds = precision_recall_curve(y_test_numeric, y_proba)

        # Find threshold for target recall
        threshold_results = []
        for threshold in np.arange(0.1, 0.9, 0.05):
            y_pred = (y_proba >= threshold).astype(int)
            acc = accuracy_score(y_test_numeric, y_pred)
            roc = roc_auc_score(y_test_numeric, y_proba)

            # Get precision/recall for positive class
            report = classification_report(y_test_numeric, y_pred, output_dict=True, zero_division=0)
            pos_precision = report['1']['precision']
            pos_recall = report['1']['recall']
            pos_f1 = report['1']['f1-score']

            threshold_results.append({
                'threshold': threshold,
                'accuracy': acc,
                'roc_auc': roc,
                'high_income_precision': pos_precision,
                'high_income_recall': pos_recall,
                'high_income_f1': pos_f1
            })

        results_df = pd.DataFrame(threshold_results)

        # Find threshold closest to target recall
        results_df['recall_diff'] = abs(results_df['high_income_recall'] - target_recall)
        optimal_idx = results_df['recall_diff'].idxmin()
        optimal_threshold = results_df.loc[optimal_idx, 'threshold']

        print(f"Target recall: {target_recall}")
        print(f"Optimal threshold: {optimal_threshold:.2f}")
        print(f"\nPerformance at optimal threshold:")
        print(f"  Accuracy: {results_df.loc[optimal_idx, 'accuracy']:.4f}")
        print(f"  High-income Precision: {results_df.loc[optimal_idx, 'high_income_precision']:.4f}")
        print(f"  High-income Recall: {results_df.loc[optimal_idx, 'high_income_recall']:.4f}")
        print(f"  High-income F1: {results_df.loc[optimal_idx, 'high_income_f1']:.4f}")

        print(f"\nThreshold Analysis Summary:")
        print(results_df[['threshold', 'accuracy', 'high_income_precision', 'high_income_recall', 'high_income_f1']].to_string(index=False, float_format='%.3f'))

        return {
            'optimal_threshold': optimal_threshold,
            'threshold_results': results_df,
            'default_threshold_metrics': results_df[results_df['threshold'] == 0.5].iloc[0].to_dict() if 0.5 in results_df['threshold'].values else None,
            'optimal_threshold_metrics': results_df.loc[optimal_idx].to_dict()
        }

    def full_model_selection_pipeline(self, X_train, X_test, y_train, y_test,
                                    perform_grid_search=True, plot_results=True,
                                    create_ensemble=True, optimize_threshold=True):
        """
        Complete model selection pipeline including CV, grid search, ensemble, and evaluation.

        Parameters:
        -----------
        create_ensemble : bool
            Whether to create stacking and voting ensemble models (default: True)
        optimize_threshold : bool
            Whether to find optimal classification threshold (default: True)
        """
        print("Starting comprehensive model selection pipeline...")
        print("="*70)

        start_time = datetime.now()

        # Step 1: Define models and parameters
        self.define_models_and_params()

        # Step 2: Cross-validation baseline
        self.perform_cross_validation(X_train, y_train)

        # Step 3: Grid search (optional)
        if perform_grid_search:
            self.perform_grid_search(X_train, y_train)

        # Step 4: Create ensemble models (optional)
        ensemble_results = None
        if create_ensemble and self.best_models:
            ensemble_results = self.create_ensemble_models(X_train, y_train)

        # Step 5: Evaluate best models on test set (including ensembles)
        if self.best_models:
            test_results = self.evaluate_best_models(X_train, X_test, y_train, y_test)
        else:
            test_results = None

        # Step 6: Threshold optimization (optional)
        threshold_results = None
        if optimize_threshold and self.best_models:
            best_model, best_model_name = self.get_best_model()
            if best_model is not None:
                threshold_results = self.find_optimal_threshold(best_model, X_test, y_test)

        # Step 7: Generate report
        report = self.generate_model_selection_report()

        # Step 8: Plot results
        if plot_results:
            self.plot_model_comparison()

        # Step 9: Get best model
        best_model, best_model_name = self.get_best_model()

        end_time = datetime.now()
        duration = end_time - start_time

        print(f"\nModel selection completed in {duration.total_seconds():.1f} seconds")
        print(f"Best overall model: {best_model_name}")

        return {
            'best_model': best_model,
            'best_model_name': best_model_name,
            'cv_results': self.cv_results,
            'grid_search_results': self.grid_search_results,
            'test_results': test_results,
            'ensemble_results': ensemble_results,
            'threshold_results': threshold_results,
            'report': report
        }

# Convenience function for quick model selection
def select_best_model(X_train, X_test, y_train, y_test,
                     cv_folds=5, scoring='roc_auc', perform_grid_search=True,
                     plot_results=True, create_ensemble=True, optimize_threshold=True,
                     random_state=42):
    """
    Convenience function to perform complete model selection with default settings.

    Parameters:
    -----------
    X_train, X_test : array-like
        Training and test feature matrices
    y_train, y_test : array-like
        Training and test target vectors
    cv_folds : int
        Number of cross-validation folds (default: 5)
    scoring : str
        Scoring metric for model evaluation (default: 'roc_auc')
    perform_grid_search : bool
        Whether to perform grid search (default: True)
    plot_results : bool
        Whether to create comparison plots (default: True)
    create_ensemble : bool
        Whether to create stacking/voting ensemble models (default: True)
    optimize_threshold : bool
        Whether to find optimal classification threshold (default: True)
    random_state : int
        Random state for reproducibility (default: 42)

    Returns:
    --------
    dict : Dictionary containing best model and evaluation results
    """
    selector = ModelSelector(
        cv_folds=cv_folds,
        scoring=scoring,
        random_state=random_state
    )

    return selector.full_model_selection_pipeline(
        X_train, X_test, y_train, y_test,
        perform_grid_search=perform_grid_search,
        plot_results=plot_results,
        create_ensemble=create_ensemble,
        optimize_threshold=optimize_threshold
    )

# Advanced model selection with custom models
def advanced_model_selection(X_train, X_test, y_train, y_test, custom_models=None):
    """
    Advanced model selection allowing custom models and parameters.
    
    Parameters:
    -----------
    X_train, X_test : array-like
        Training and test feature matrices
    y_train, y_test : array-like
        Training and test target vectors
    custom_models : dict, optional
        Custom models dictionary in format:
        {
            'Model Name': {
                'model': sklearn_model_instance,
                'params': parameter_grid_dict
            }
        }
    
    Returns:
    --------
    dict : Dictionary containing best model and evaluation results
    """
    selector = ModelSelector()
    
    if custom_models:
        selector.models.update(custom_models)
        print(f"Added {len(custom_models)} custom models")
    
    return selector.full_model_selection_pipeline(X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    print("Adult Census Model Selection Pipeline")
    print("This module provides comprehensive model selection with CV and grid search.")
    print("Use select_best_model() function for quick model selection.")
    
    # Example usage
    print("\nExample usage:")
    print("""
    from src.preprocessing import preprocess_adult_census_data
    from src.model_selection import select_best_model
    from src.load_dataset import load_dataset
    
    # Load and preprocess data
    df = load_dataset("sagnikpatra", "uci-adult-census-data-dataset", "adult_test.csv")
    results = preprocess_adult_census_data(df)
    
    # Perform model selection
    model_results = select_best_model(
        X_train=results['X_train'],
        X_test=results['X_test'],
        y_train=results['y_train'],
        y_test=results['y_test'],
        cv_folds=5,
        scoring='roc_auc'
    )
    
    # Get the best model
    best_model = model_results['best_model']
    best_model_name = model_results['best_model_name']
    """)
