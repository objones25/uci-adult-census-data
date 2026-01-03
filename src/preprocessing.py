import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.ensemble import IsolationForest
from imblearn.over_sampling import SMOTE
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class AdultCensusPreprocessor:
    """
    Comprehensive preprocessing pipeline for UCI Adult Census dataset.
    Handles data cleaning, feature engineering, encoding, and preparation for ML models.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.categorical_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        self.continuous_features = ['Age', 'fnlwgt', 'Education_Num', 'Capital_Gain', 'Capital_Loss', 'Hours_per_week']
        self.categorical_features = ['Workclass', 'Education', 'Martial_Status', 'Occupation', 'Relationship', 'Race', 'Sex', 'Country']
        self.outlier_thresholds = {}
        
    def clean_and_validate_data(self, df):
        """
        Clean dataset by removing metadata rows and handling basic data quality issues.
        """
        print("Starting data cleaning...")
        
        # Remove metadata rows (like "|1x3 Cross validator")
        df_clean = df.copy()
        
        # Remove rows where Age is not numeric (metadata rows)
        df_clean = df_clean[pd.to_numeric(df_clean['Age'], errors='coerce').notna()]
        
        # Convert Age to numeric
        df_clean['Age'] = pd.to_numeric(df_clean['Age'])
        
        # Handle missing values represented as strings
        df_clean = df_clean.replace(['?', ' ?', '  ?'], np.nan)
        
        # Remove duplicates
        initial_shape = df_clean.shape[0]
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = initial_shape - df_clean.shape[0]
        
        print(f"Removed {duplicates_removed} duplicate rows")
        print(f"Dataset shape after cleaning: {df_clean.shape}")
        
        return df_clean
    
    def analyze_missing_values(self, df):
        """
        Analyze missing value patterns in the dataset.
        """
        print("\n=== Missing Value Analysis ===")
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        missing_summary = pd.DataFrame({
            'Missing_Count': missing_counts,
            'Missing_Percentage': missing_percentages
        }).sort_values('Missing_Count', ascending=False)
        
        print(missing_summary[missing_summary['Missing_Count'] > 0])
        return missing_summary
    
    def handle_missing_values(self, df):
        """
        Handle missing values using domain-specific rules and imputation strategies.
        """
        print("\nHandling missing values...")
        df_imputed = df.copy()
        
        # Domain-specific imputation rules
        if 'Workclass' in df_imputed.columns:
            df_imputed['Workclass'].fillna('Private', inplace=True)  # Most common
            
        if 'Country' in df_imputed.columns:
            df_imputed['Country'].fillna('United-States', inplace=True)  # Most common
            
        if 'Occupation' in df_imputed.columns:
            df_imputed['Occupation'].fillna('Other-service', inplace=True)  # Conservative choice
        
        # Simple imputation for categorical features
        categorical_imputer = SimpleImputer(strategy='most_frequent')
        for col in self.categorical_features:
            if col in df_imputed.columns and df_imputed[col].isnull().any():
                df_imputed[col] = categorical_imputer.fit_transform(df_imputed[[col]]).ravel()
        
        # KNN imputation for continuous features where relationships matter
        continuous_cols = [col for col in self.continuous_features if col in df_imputed.columns]
        if any(df_imputed[continuous_cols].isnull().any()):
            knn_imputer = KNNImputer(n_neighbors=5)
            df_imputed[continuous_cols] = knn_imputer.fit_transform(df_imputed[continuous_cols])
        
        print("Missing values handled successfully")
        return df_imputed
    
    def analyze_skewness(self, df):
        """
        Analyze skewness of continuous features and suggest transformations.
        """
        print("\n=== Skewness Analysis ===")
        skewness_results = {}
        
        for col in self.continuous_features:
            if col in df.columns:
                skew_value = stats.skew(df[col].dropna())
                skewness_results[col] = skew_value
                
                if abs(skew_value) > 1:
                    severity = "Highly skewed"
                elif abs(skew_value) > 0.5:
                    severity = "Moderately skewed"
                else:
                    severity = "Approximately normal"
                    
                print(f"{col}: {skew_value:.3f} ({severity})")
        
        return skewness_results
    
    def apply_log_transformations(self, df):
        """
        Apply log transformations to highly skewed features to reduce skewness.
        """
        print("\nApplying log transformations to highly skewed features...")
        df_transformed = df.copy()
        
        # Features that benefit from log transformation (highly skewed)
        log_transform_features = ['fnlwgt', 'Capital_Gain', 'Capital_Loss']
        
        for col in log_transform_features:
            if col in df_transformed.columns:
                # Add 1 to handle zero values, then apply log transformation
                original_skew = stats.skew(df_transformed[col].dropna())
                
                # Apply log1p (log(1+x)) transformation
                df_transformed[f'{col}_log'] = np.log1p(df_transformed[col])
                new_skew = stats.skew(df_transformed[f'{col}_log'].dropna())
                
                print(f"{col}: Original skew = {original_skew:.3f}, After log transform = {new_skew:.3f}")
                
                # Keep the transformed version if it reduces skewness significantly
                if abs(new_skew) < abs(original_skew) * 0.7:  # 30% improvement threshold
                    print(f"  → Keeping log-transformed {col}")
                    # Don't drop original yet - let feature selection decide
                else:
                    print(f"  → Log transformation didn't improve {col} significantly, removing log version")
                    df_transformed.drop(f'{col}_log', axis=1, inplace=True)
        
        # For Age, apply square root transformation instead of log (since age can't be 0)
        if 'Age' in df_transformed.columns:
            original_skew = stats.skew(df_transformed['Age'].dropna())
            df_transformed['Age_sqrt'] = np.sqrt(df_transformed['Age'])
            new_skew = stats.skew(df_transformed['Age_sqrt'].dropna())
            
            print(f"Age: Original skew = {original_skew:.3f}, After sqrt transform = {new_skew:.3f}")
            
            if abs(new_skew) < abs(original_skew) * 0.7:
                print(f"  → Keeping sqrt-transformed Age")
            else:
                print(f"  → Sqrt transformation didn't improve Age significantly, removing sqrt version")
                df_transformed.drop('Age_sqrt', axis=1, inplace=True)
        
        print(f"Dataset shape after transformations: {df_transformed.shape}")
        return df_transformed
    
    def detect_outliers(self, df):
        """
        Detect outliers using multiple methods: IQR, Z-score, and domain knowledge.
        """
        print("\n=== Outlier Detection ===")
        outlier_summary = {}
        
        for col in self.continuous_features:
            if col in df.columns:
                # IQR method
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Z-score method
                z_scores = np.abs(stats.zscore(df[col]))
                z_outliers = z_scores > 3
                
                # IQR outliers
                iqr_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                
                outlier_summary[col] = {
                    'IQR_outliers': iqr_outliers.sum(),
                    'Z_score_outliers': z_outliers.sum(),
                    'IQR_bounds': (lower_bound, upper_bound),
                    'percentiles': (df[col].quantile(0.01), df[col].quantile(0.99))
                }
                
                print(f"{col}: IQR outliers: {iqr_outliers.sum()}, Z-score outliers: {z_outliers.sum()}")
        
        return outlier_summary
    
    def remove_extreme_outliers(self, df):
        """
        Remove extreme outliers based on domain knowledge and statistical thresholds.
        """
        print("\nRemoving extreme outliers...")
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        # Domain-specific outlier removal
        if 'fnlwgt' in df_clean.columns:
            # Remove extremely high final weights (>1M based on data distribution)
            df_clean = df_clean[df_clean['fnlwgt'] <= 1000000]
            
        if 'Hours_per_week' in df_clean.columns:
            # Remove unrealistic work hours
            df_clean = df_clean[(df_clean['Hours_per_week'] >= 1) & (df_clean['Hours_per_week'] <= 80)]
            
        if 'Age' in df_clean.columns:
            # Keep reasonable age range
            df_clean = df_clean[(df_clean['Age'] >= 16) & (df_clean['Age'] <= 90)]
        
        # Cap extreme capital gains/losses at 99th percentile
        for col in ['Capital_Gain', 'Capital_Loss']:
            if col in df_clean.columns:
                cap_value = df_clean[col].quantile(0.99)
                df_clean[col] = df_clean[col].clip(upper=cap_value)
        
        rows_removed = initial_rows - len(df_clean)
        print(f"Removed {rows_removed} rows with extreme outliers")
        print(f"Dataset shape after outlier removal: {df_clean.shape}")
        
        return df_clean
    
    def create_age_buckets(self, df):
        """
        Create meaningful age groups based on career stages.
        """
        df_featured = df.copy()
        
        # Define age buckets based on career stages
        age_bins = [0, 25, 35, 45, 55, 65, 100]
        age_labels = ['Young', 'Early-Career', 'Mid-Career', 'Senior', 'Pre-Retirement', 'Retirement']
        
        df_featured['Age_Group'] = pd.cut(df_featured['Age'], bins=age_bins, labels=age_labels, right=False)
        
        return df_featured
    
    def create_interaction_features(self, df):
        """
        Create interaction features between key predictors to capture
        combined effects that individual features miss.

        Interactions created:
        - Occupation × Education: Professional roles + education level
        - Age × Occupation: Experience/seniority within occupation
        - Workclass × Occupation: Employment type + role combinations
        - Marital_Status × Age: Life stage patterns
        """
        print("\nCreating interaction features...")
        df_interact = df.copy()
        interactions_created = 0

        # 1. Occupation × Education interaction
        if 'Occupation' in df_interact.columns and 'Education' in df_interact.columns:
            df_interact['Occupation_Education'] = (
                df_interact['Occupation'].astype(str) + '_' +
                df_interact['Education'].astype(str)
            )
            interactions_created += 1
            print("  Created: Occupation_Education")

        # 2. Age × Occupation interaction (using Age_Group if available)
        if 'Occupation' in df_interact.columns:
            if 'Age_Group' in df_interact.columns:
                df_interact['Age_Occupation'] = (
                    df_interact['Age_Group'].astype(str) + '_' +
                    df_interact['Occupation'].astype(str)
                )
            elif 'Age' in df_interact.columns:
                # Create age groups on the fly if Age_Group doesn't exist
                age_bins = [0, 25, 35, 45, 55, 65, 100]
                age_labels = ['Young', 'Early', 'Mid', 'Senior', 'PreRet', 'Ret']
                age_group = pd.cut(df_interact['Age'], bins=age_bins, labels=age_labels, right=False)
                df_interact['Age_Occupation'] = (
                    age_group.astype(str) + '_' +
                    df_interact['Occupation'].astype(str)
                )
            interactions_created += 1
            print("  Created: Age_Occupation")

        # 3. Workclass × Occupation interaction
        if 'Workclass' in df_interact.columns and 'Occupation' in df_interact.columns:
            df_interact['Workclass_Occupation'] = (
                df_interact['Workclass'].astype(str) + '_' +
                df_interact['Occupation'].astype(str)
            )
            interactions_created += 1
            print("  Created: Workclass_Occupation")

        # 4. Marital_Status × Age interaction
        if 'Martial_Status' in df_interact.columns:
            if 'Age_Group' in df_interact.columns:
                df_interact['Marital_Age'] = (
                    df_interact['Martial_Status'].astype(str) + '_' +
                    df_interact['Age_Group'].astype(str)
                )
            elif 'Age' in df_interact.columns:
                age_bins = [0, 25, 35, 45, 55, 65, 100]
                age_labels = ['Young', 'Early', 'Mid', 'Senior', 'PreRet', 'Ret']
                age_group = pd.cut(df_interact['Age'], bins=age_bins, labels=age_labels, right=False)
                df_interact['Marital_Age'] = (
                    df_interact['Martial_Status'].astype(str) + '_' +
                    age_group.astype(str)
                )
            interactions_created += 1
            print("  Created: Marital_Age")

        # 5. Hours × Occupation interaction (income scales with hours in some jobs)
        if 'Hours_per_week' in df_interact.columns and 'Occupation' in df_interact.columns:
            # Create hours buckets for interaction
            hours_bins = [0, 20, 35, 45, 60, 100]
            hours_labels = ['VeryPart', 'PartTime', 'FullTime', 'OverTime', 'Extreme']
            hours_group = pd.cut(df_interact['Hours_per_week'], bins=hours_bins, labels=hours_labels, right=False)
            df_interact['Hours_Occupation'] = (
                hours_group.astype(str) + '_' +
                df_interact['Occupation'].astype(str)
            )
            interactions_created += 1
            print("  Created: Hours_Occupation")

        # 6. Numeric interaction: Age squared (captures peak earning years)
        if 'Age' in df_interact.columns:
            df_interact['Age_squared'] = df_interact['Age'] ** 2
            interactions_created += 1
            print("  Created: Age_squared")

        # 7. Numeric interaction: Education density (education relative to age)
        if 'Education_Num' in df_interact.columns and 'Age' in df_interact.columns:
            # Higher values = more education for age
            df_interact['Education_Age_Ratio'] = df_interact['Education_Num'] / df_interact['Age']
            interactions_created += 1
            print("  Created: Education_Age_Ratio")

        # 8. Capital × Professional interaction (investment income by professional status)
        if 'Capital_Gain' in df_interact.columns and 'Is_Professional' in df_interact.columns:
            df_interact['Capital_Professional'] = df_interact['Capital_Gain'] * df_interact['Is_Professional']
            interactions_created += 1
            print("  Created: Capital_Professional")

        print(f"  Total interaction features created: {interactions_created}")
        return df_interact

    def engineer_predictive_features(self, df):
        """
        Create new features to improve predictive power.
        """
        print("\nEngineering predictive features...")
        df_featured = df.copy()
        
        # Capital features
        if 'Capital_Gain' in df_featured.columns and 'Capital_Loss' in df_featured.columns:
            df_featured['Capital_Net'] = df_featured['Capital_Gain'] - df_featured['Capital_Loss']
            df_featured['Has_Capital_Gain'] = (df_featured['Capital_Gain'] > 0).astype(int)
            df_featured['Has_Capital_Loss'] = (df_featured['Capital_Loss'] > 0).astype(int)
            df_featured['Has_Capital_Activity'] = ((df_featured['Capital_Gain'] > 0) | 
                                                 (df_featured['Capital_Loss'] > 0)).astype(int)
        
        # Work intensity
        if 'Hours_per_week' in df_featured.columns:
            df_featured['Work_Intensity'] = df_featured['Hours_per_week'] / 40  # Relative to full-time
            df_featured['Is_Full_Time'] = (df_featured['Hours_per_week'] >= 35).astype(int)
            df_featured['Is_Part_Time'] = (df_featured['Hours_per_week'] < 35).astype(int)
        
        # Education features
        if 'Education_Num' in df_featured.columns:
            df_featured['High_Education'] = (df_featured['Education_Num'] >= 13).astype(int)  # Bachelor's+
            df_featured['Graduate_Degree'] = (df_featured['Education_Num'] >= 15).astype(int)  # Master's+
        
        # Professional indicators
        if 'Occupation' in df_featured.columns:
            professional_occupations = ['Prof-specialty', 'Exec-managerial', 'Tech-support']
            df_featured['Is_Professional'] = df_featured['Occupation'].isin(professional_occupations).astype(int)
        
        # Marital status simplification
        if 'Martial_Status' in df_featured.columns:
            married_statuses = ['Married-civ-spouse', 'Married-spouse-absent', 'Married-AF-spouse']
            df_featured['Is_Married'] = df_featured['Martial_Status'].isin(married_statuses).astype(int)
        
        print(f"Created {len(df_featured.columns) - len(df.columns)} new features")
        return df_featured
    
    def handle_categorical_encoding(self, df, target_col='Target', fit=True):
        """
        Handle categorical encoding using mixed strategy based on cardinality.
        """
        print("\nEncoding categorical features...")
        df_encoded = df.copy()
        
        # Separate features by cardinality for different encoding strategies
        low_cardinality = ['Sex', 'Race']  # One-hot encoding
        medium_cardinality = ['Workclass', 'Education', 'Martial_Status', 'Occupation', 'Relationship']  # Target encoding
        high_cardinality = ['Country']  # Frequency encoding + grouping

        # Interaction features - target encoding (high cardinality but meaningful combinations)
        interaction_features = ['Occupation_Education', 'Age_Occupation', 'Workclass_Occupation', 'Marital_Age', 'Hours_Occupation']
        # Add interaction features that exist in the dataframe to medium cardinality for target encoding
        for feat in interaction_features:
            if feat in df_encoded.columns:
                medium_cardinality.append(feat)
        
        # One-hot encoding for low cardinality features
        for col in low_cardinality:
            if col in df_encoded.columns:
                if fit:
                    encoder = OneHotEncoder(sparse_output=False, drop='first')
                    encoded_cols = encoder.fit_transform(df_encoded[[col]])
                    self.categorical_encoders[col] = encoder
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]
                else:
                    encoder = self.categorical_encoders[col]
                    encoded_cols = encoder.transform(df_encoded[[col]])
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]
                
                # Add encoded columns
                encoded_df = pd.DataFrame(encoded_cols, columns=feature_names, index=df_encoded.index)
                df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
                df_encoded.drop(col, axis=1, inplace=True)
        
        # Target encoding for medium cardinality features
        if target_col in df_encoded.columns:
            print(f"Target column before encoding: {df_encoded[target_col].value_counts()}")
            
            # Map target to numeric values first - handle spaces in values
            target_numeric = df_encoded[target_col].map({
                '<=50K': 0, '>50K': 1, 
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
            
            print(f"Target mapping results: {target_numeric.value_counts()}")
            print(f"NaN values after mapping: {target_numeric.isna().sum()}")
            
            # Only drop rows where target mapping failed (resulted in NaN)
            valid_target_mask = target_numeric.notna()
            
            if valid_target_mask.sum() == 0:
                print("Warning: All target values resulted in NaN after mapping. Skipping target encoding.")
            else:
                df_encoded = df_encoded[valid_target_mask]
                target_numeric = target_numeric[valid_target_mask]
                target_mean = target_numeric.mean()
                
                # Target value mapping for encoding (handles all variants)
                target_value_map = {
                    '<=50K': 0, '>50K': 1,
                    '<=50K.': 0, '>50K.': 1,
                    ' <=50K': 0, ' >50K': 1,
                    ' <=50K.': 0, ' >50K.': 1
                }

                for col in medium_cardinality:
                    if col in df_encoded.columns:
                        if fit:
                            # Calculate target encoding with smoothing
                            target_encoded = df_encoded.groupby(col)[target_col].apply(
                                lambda x, tvm=target_value_map: x.map(tvm).mean()
                            ).fillna(target_mean)
                            self.categorical_encoders[col] = target_encoded
                        else:
                            target_encoded = self.categorical_encoders[col]
                        
                        df_encoded[f"{col}_target_encoded"] = df_encoded[col].map(target_encoded).fillna(target_mean)
                        df_encoded.drop(col, axis=1, inplace=True)
        
        # Frequency encoding for high cardinality features
        for col in high_cardinality:
            if col in df_encoded.columns:
                if fit:
                    # Group rare categories
                    value_counts = df_encoded[col].value_counts()
                    rare_threshold = len(df_encoded) * 0.01  # Less than 1% frequency
                    rare_categories = value_counts[value_counts < rare_threshold].index
                    
                    df_encoded[col] = df_encoded[col].replace(rare_categories, 'Other')
                    
                    # Frequency encoding
                    freq_encoding = df_encoded[col].value_counts().to_dict()
                    self.categorical_encoders[col] = freq_encoding
                else:
                    freq_encoding = self.categorical_encoders[col]
                
                df_encoded[f"{col}_frequency"] = df_encoded[col].map(freq_encoding).fillna(1)
                df_encoded.drop(col, axis=1, inplace=True)
        
        # Handle Age_Group categorical column - convert to numeric
        if 'Age_Group' in df_encoded.columns:
            age_group_mapping = {
                'Young': 1, 'Early-Career': 2, 'Mid-Career': 3, 
                'Senior': 4, 'Pre-Retirement': 5, 'Retirement': 6
            }
            df_encoded['Age_Group_numeric'] = df_encoded['Age_Group'].map(age_group_mapping)
            df_encoded.drop('Age_Group', axis=1, inplace=True)
        
        return df_encoded
    
    def select_optimal_features(self, X, y, k=15):
        """
        Select optimal features using mutual information and correlation analysis.
        """
        print(f"\nSelecting top {k} features...")
        
        # Convert target to numeric if needed
        if y.dtype == 'object':
            y_numeric = y.map({
                '<=50K': 0, '>50K': 1, 
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
        else:
            y_numeric = y
        
        # Remove any NaN values
        valid_mask = y_numeric.notna()
        X_clean = X[valid_mask]
        y_clean = y_numeric[valid_mask]
        
        print(f"Valid samples for feature selection: {len(X_clean)}")
        
        # Mutual information feature selection
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        X_selected = selector.fit_transform(X_clean, y_clean)
        
        # Get selected feature names
        selected_features = X_clean.columns[selector.get_support()].tolist()
        
        print(f"Selected features: {selected_features}")
        return X_selected, selected_features, selector
    
    def handle_class_imbalance(self, X, y, method='smote'):
        """
        Handle class imbalance using SMOTE or other techniques.
        """
        print(f"\nHandling class imbalance using {method}...")
        
        # Convert target to numeric if needed
        if y.dtype == 'object':
            y_numeric = y.map({
                '<=50K': 0, '>50K': 1, 
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
        else:
            y_numeric = y
        
        # Remove any NaN values
        valid_mask = y_numeric.notna()
        X_clean = X[valid_mask]
        y_clean = y_numeric[valid_mask]
        
        print(f"Original class distribution: {pd.Series(y_clean).value_counts().to_dict()}")
        
        if method == 'smote':
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X_clean, y_clean)
            print(f"After SMOTE: {pd.Series(y_resampled).value_counts().to_dict()}")
            return X_resampled, y_resampled
        
        return X_clean, y_clean
    
    def split_data(self, df, target_col='Target', test_size=0.2):
        """
        Split data into train and test sets with stratification.
        """
        print(f"\nSplitting data: {100*(1-test_size):.0f}% train, {100*test_size:.0f}% test")
        
        # Ensure no NaN values in target column
        df_clean = df.dropna(subset=[target_col])
        
        X = df_clean.drop(target_col, axis=1)
        y = df_clean[target_col]
        
        # Convert target to numeric for stratification - handle spaces in values
        if y.dtype == 'object':
            y_numeric = y.map({
                '<=50K': 0, '>50K': 1, 
                '<=50K.': 0, '>50K.': 1,
                ' <=50K': 0, ' >50K': 1,
                ' <=50K.': 0, ' >50K.': 1
            })
        else:
            y_numeric = y
        
        # Remove any remaining NaN values after mapping
        valid_indices = y_numeric.notna()
        X = X[valid_indices]
        y = y[valid_indices]
        y_numeric = y_numeric[valid_indices]
        
        print(f"Valid samples after target mapping: {len(X)}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, 
            stratify=y_numeric
        )
        
        print(f"Train set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test=None, fit=True):
        """
        Scale numerical features using StandardScaler.
        """
        print("\nScaling features...")
        
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        else:
            X_train_scaled = self.scaler.transform(X_train)
            X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def generate_preprocessing_report(self, df_original, df_processed):
        """
        Generate a comprehensive preprocessing report.
        """
        print("\n" + "="*50)
        print("PREPROCESSING REPORT")
        print("="*50)
        
        print(f"Original dataset shape: {df_original.shape}")
        print(f"Processed dataset shape: {df_processed.shape}")
        print(f"Features added: {df_processed.shape[1] - df_original.shape[1]}")
        print(f"Rows removed: {df_original.shape[0] - df_processed.shape[0]}")
        
        # Feature types summary
        numeric_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nFinal feature composition:")
        print(f"- Numeric features: {len(numeric_features)}")
        print(f"- Categorical features: {len(categorical_features)}")
        
        return {
            'original_shape': df_original.shape,
            'processed_shape': df_processed.shape,
            'numeric_features': numeric_features,
            'categorical_features': categorical_features
        }
    
    def preprocess_pipeline(self, df, target_col='Target', apply_smote=True, feature_selection_k=25):
        """
        Main preprocessing pipeline that orchestrates all preprocessing steps.
        """
        print("Starting comprehensive preprocessing pipeline...")
        print("="*60)
        
        # Store original for reporting
        df_original = df.copy()
        
        # Step 1: Data cleaning and validation
        df_clean = self.clean_and_validate_data(df)
        
        # Step 2: Missing value analysis and handling
        self.analyze_missing_values(df_clean)
        df_imputed = self.handle_missing_values(df_clean)
        
        # Step 3: Skewness analysis
        skewness_results = self.analyze_skewness(df_imputed)
        
        # Step 4: Apply log transformations to reduce skewness
        df_transformed = self.apply_log_transformations(df_imputed)
        
        # Step 5: Outlier detection and removal
        outlier_summary = self.detect_outliers(df_transformed)
        df_no_outliers = self.remove_extreme_outliers(df_transformed)
        
        # Step 6: Feature engineering
        df_featured = self.create_age_buckets(df_no_outliers)
        df_featured = self.engineer_predictive_features(df_featured)

        # Step 7: Create interaction features
        df_featured = self.create_interaction_features(df_featured)

        # Step 8: Categorical encoding
        df_encoded = self.handle_categorical_encoding(df_featured, target_col, fit=True)
        
        # Check if we have any data left after encoding
        if df_encoded.empty:
            raise ValueError("No data remaining after categorical encoding. Check target column values.")
        
        print(f"Data shape after encoding: {df_encoded.shape}")
        print(f"Target column unique values: {df_encoded[target_col].unique()}")
        
        # Step 9: Train-test split
        X_train, X_test, y_train, y_test = self.split_data(df_encoded, target_col)

        # Step 10: Feature scaling
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test, fit=True)

        # Step 11: Feature selection
        X_train_selected, selected_features, feature_selector = self.select_optimal_features(
            X_train_scaled, y_train, k=feature_selection_k
        )
        X_test_selected = feature_selector.transform(X_test_scaled)

        # Step 12: Handle class imbalance (optional)
        if apply_smote:
            X_train_final, y_train_final = self.handle_class_imbalance(X_train_selected, y_train)
        else:
            X_train_final, y_train_final = X_train_selected, y_train
        
        # Generate report
        report = self.generate_preprocessing_report(df_original, df_encoded)
        
        # Store feature names for later use
        self.feature_names = selected_features
        
        print("\nPreprocessing pipeline completed successfully!")
        
        return {
            'X_train': X_train_final,
            'X_test': X_test_selected,
            'y_train': y_train_final,
            'y_test': y_test,
            'feature_names': selected_features,
            'preprocessing_report': report,
            'skewness_analysis': skewness_results,
            'outlier_summary': outlier_summary
        }

# Convenience function for easy usage
def preprocess_adult_census_data(df, target_col='Target', apply_smote=True, feature_selection_k=25, random_state=42):
    """
    Convenience function to preprocess Adult Census data with default settings.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Raw Adult Census dataset
    target_col : str
        Name of target column (default: 'Target')
    apply_smote : bool
        Whether to apply SMOTE for class imbalance (default: True)
    feature_selection_k : int
        Number of top features to select (default: 15)
    random_state : int
        Random state for reproducibility (default: 42)
    
    Returns:
    --------
    dict : Dictionary containing processed data and metadata
    """
    preprocessor = AdultCensusPreprocessor(random_state=random_state)
    return preprocessor.preprocess_pipeline(df, target_col, apply_smote, feature_selection_k)

if __name__ == "__main__":
    # Example usage
    print("Adult Census Data Preprocessor")
    print("This module provides comprehensive preprocessing for the UCI Adult Census dataset.")
    print("Use preprocess_adult_census_data() function for quick preprocessing.")
