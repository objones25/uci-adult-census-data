# UCI Adult Census Income Classification

A comprehensive machine learning pipeline for predicting whether individuals earn more than $50,000 per year based on demographic data from the UCI Adult Census dataset.

## Project Overview

This project implements a complete end-to-end machine learning solution for income classification using demographic features. The pipeline includes advanced preprocessing, feature engineering, model selection with cross-validation and grid search, and comprehensive evaluation.

## Dataset

**Source**: [UCI Adult Census Dataset](http://archive.ics.uci.edu/ml/datasets/Adult)  
**Task**: Binary classification - predict if income >$50K or ≤$50K  
**Size**: 16,282 samples with 15 features

### Features

- **Age** - continuous
- **Workclass** - categorical
- **fnlwgt** - final weight, continuous
- **Education** - categorical
- **Education_Num** - years of education, continuous
- **Martial_Status** - categorical
- **Occupation** - categorical
- **Relationship** - categorical
- **Race** - categorical
- **Sex** - categorical
- **Capital_Gain** - continuous
- **Capital_Loss** - continuous
- **Hours_per_week** - continuous
- **Country** - categorical
- **Target** - income level (≤50K vs >50K)

## Key Results

### Model Performance

- **Best Model**: Gradient Boosting Classifier
- **Test Accuracy**: 86.24%
- **ROC-AUC**: 0.9168
- **Training Time**: 8.1 seconds

### Performance by Class

| Class | Precision | Recall | F1-Score | Support |
| ----- | --------- | ------ | -------- | ------- |
| ≤50K  | 0.91      | 0.91   | 0.91     | 2,471   |
| >50K  | 0.71      | 0.70   | 0.71     | 762     |

### Recent Improvements

The model performance was significantly improved by adding **interaction features**:

| Metric | Before | After | Improvement |
| ------ | ------ | ----- | ----------- |
| Accuracy | 81.19% | 86.24% | +5.05% |
| ROC-AUC | 0.8638 | 0.9168 | +0.053 |
| >50K Precision | 0.59 | 0.71 | +0.12 |
| >50K Recall | 0.64 | 0.70 | +0.06 |
| >50K F1-Score | 0.62 | 0.71 | +0.09 |

### Interaction Features Added

- **Occupation × Education**: Captures how education level impacts income differently across occupations
- **Age × Occupation**: Captures experience/seniority effects within each occupation
- **Workclass × Occupation**: Distinguishes self-employed vs employed professionals
- **Marital_Status × Age**: Captures life-stage income patterns

### Remaining Limitations

The model still has room for improvement on high-income prediction:

- **High-income recall**: 70% (misses 30% of high earners)
- **High-income precision**: 71% (29% false positive rate)

Potential further improvements:

1. **Cost-Sensitive Learning**: Adjust class weights to penalize high-income misclassification
2. **Threshold Optimization**: Tune classification threshold for specific business needs
3. **External Data**: Incorporate economic indicators, cost of living adjustments

## Project Structure

```
uci-adult-census-data/
├── src/
│   ├── load_dataset.py      # Data loading from Kaggle
│   ├── preprocessing.py     # Comprehensive preprocessing pipeline
│   ├── model_selection.py   # CV + Grid Search implementation
│   └── main.py             # End-to-end pipeline with optimal parameters
├── models/
│   └── optimal_adult_census_model.pkl  # Trained model
├── results/
│   ├── pipeline_summary.json           # Complete results summary
│   └── feature_importance.csv          # Feature importance rankings
├── test_preprocessing.py    # Preprocessing pipeline tests
├── test_model_selection.py # Model selection tests
└── README.md
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd uci-adult-census-data

# Install dependencies using uv
uv sync

# Or using pip
pip install -r requirements.txt
```

## Usage

### Quick Start - Complete Pipeline

```python
# Run the complete optimized pipeline
python src/main.py
```

### Step-by-Step Usage

#### 1. Data Loading

```python
from src.load_dataset import load_dataset

df = load_dataset(
    user_name="sagnikpatra",
    dataset_name="uci-adult-census-data-dataset",
    file_name="adult_test.csv"
)
```

#### 2. Preprocessing

```python
from src.preprocessing import preprocess_adult_census_data

results = preprocess_adult_census_data(
    df=df,
    target_col='Target',
    apply_smote=True,
    feature_selection_k=20,
    random_state=42
)

X_train = results['X_train']
X_test = results['X_test']
y_train = results['y_train']
y_test = results['y_test']
```

#### 3. Model Selection

```python
from src.model_selection import select_best_model

model_results = select_best_model(
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    cv_folds=5,
    scoring='roc_auc'
)

best_model = model_results['best_model']
```

#### 4. Making Predictions

```python
import pickle

# Load trained model
with open('models/optimal_adult_census_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Preprocess new data
new_data_processed = preprocess_adult_census_data(new_data)

# Make predictions
predictions = model.predict(new_data_processed['X_test'])
probabilities = model.predict_proba(new_data_processed['X_test'])

# Interpret: 0 = ≤50K, 1 = >50K
```

## Pipeline Components

### Preprocessing Pipeline

- **Data Cleaning**: Removes metadata rows, handles missing values, removes duplicates
- **Skewness Reduction**: Log transformations for fnlwgt and Capital_Gain, sqrt for Age
- **Outlier Handling**: Domain-specific rules + statistical methods (IQR, Z-score)
- **Feature Engineering**: Age buckets, capital features, work intensity, education levels
- **Interaction Features**: Occupation×Education, Age×Occupation, Workclass×Occupation, Marital_Status×Age
- **Categorical Encoding**: Mixed strategy (one-hot, target, frequency encoding)
- **Feature Selection**: Mutual information-based selection of top 20 features
- **Class Balancing**: SMOTE oversampling for balanced training

### Model Selection

- **Cross-Validation**: Stratified K-fold for robust evaluation
- **Grid Search**: Comprehensive hyperparameter tuning
- **Models Tested**: Logistic Regression, Random Forest, Gradient Boosting, K-NN
- **Evaluation Metrics**: ROC-AUC, accuracy, precision, recall, F1-score

### Key Features Selected (Top 10 by Importance)

1. **Marital_Age_target_encoded** (0.3972) - Life-stage income patterns
2. **Occupation_Education_target_encoded** (0.1026) - Role + education interaction
3. **Education_Num** (0.0716) - Years of education
4. **Relationship_target_encoded** (0.0551) - Family role indicator
5. **Age_Occupation_target_encoded** (0.0541) - Experience within occupation
6. **Capital_Gain_log** (0.0443) - Investment income (log-transformed)
7. **Capital_Net** (0.0425) - Net capital gains/losses
8. **Work_Intensity** (0.0299) - Hours relative to full-time
9. **Age** (0.0294) - Raw age
10. **Age_sqrt** (0.0267) - Transformed age feature

## Model Performance Analysis

### Strengths

- **High Overall Accuracy**: 86.24% on test set
- **Excellent Low-Income Prediction**: 91% recall for ≤50K class
- **Good High-Income Prediction**: 70% recall for >50K class
- **High ROC-AUC**: 0.9168 indicates strong discriminative ability
- **Robust Pipeline**: Comprehensive validation and error handling

### Key Insights

- **Interaction features dominate**: The top feature (Marital_Age) is an interaction, contributing ~40% of importance
- **Target encoding works well**: Most top features use target encoding for categorical variables
- **Life-stage matters most**: Marital status combined with age is the strongest predictor of income

## Testing

```bash
# Test preprocessing pipeline
python test_preprocessing.py

# Test model selection pipeline
python test_model_selection.py

# Run complete pipeline
python src/main.py
```

## Dependencies

- pandas >= 2.3.3
- numpy >= 2.4.0
- scikit-learn >= 1.8.0
- imbalanced-learn >= 0.12.0
- matplotlib >= 3.10.8
- seaborn >= 0.13.0
- scipy >= 1.14.0
- kagglehub >= 0.3.13

## License

This project is for educational and research purposes.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## Acknowledgments

- UCI Machine Learning Repository for the Adult Census dataset
- Kaggle for hosting the dataset
- scikit-learn community for excellent ML tools
