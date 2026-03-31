import pandas as pd
import numpy as np
import json
import joblib
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TOXICITY_COLUMNS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
]

def load_data():
    """Load features and align with target labels."""
    logger.info("Loading engineered features and raw targets...")
    X = pd.read_csv('../data/features_tox21.csv')
    y_raw = pd.read_csv('../data/cleaned_tox21.csv')[TOXICITY_COLUMNS]
    
    # DROP targets and ID columns from X to prevent target leakage and object-type errors
    drop_cols = ['smiles', 'mol_id'] + TOXICITY_COLUMNS
    # Only drop if the columns exist to avoid KeyErrors
    drop_cols = [c for c in drop_cols if c in X.columns]
    X = X.drop(columns=drop_cols)
    
    # Ensure alignment (drop any rows lost during feature engineering)
    valid_idx = X.index.intersection(y_raw.index)
    X = X.loc[valid_idx]
    y_raw = y_raw.loc[valid_idx]
    
    return X, y_raw

def add_outlier_features(X, stats_path):
    """Append ZINC250k Z-score outlier features."""
    logger.info(f"Appending ZINC250k outlier features from {stats_path}...")
    with open(stats_path, 'r') as f:
        zinc_stats = json.load(f)
        
    # Calculate Z-scores for continuous drug-likeness metrics
    X['LogP_zscore'] = (X['LogP'] - zinc_stats['LogP_mean']) / zinc_stats['LogP_std']
    X['MolWt_zscore'] = (X['MolWt'] - zinc_stats['MolWt_mean']) / zinc_stats['MolWt_std']
    
    return X

def train_xgboost_multi_task(X, y_raw):
    """Train individual XGBClassifiers with tailored class weights."""
    # Create missing mask BEFORE imputation
    missing_mask = y_raw.isna()
    y_imputed = y_raw.fillna(0).values
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_imputed, test_size=0.2, random_state=42)
    _, mask_test = train_test_split(missing_mask, test_size=0.2, random_state=42)
    
    models = {}
    auc_scores = []

    logger.info("Starting Multi-Task XGBoost training loop...")
    for i, col in enumerate(TOXICITY_COLUMNS):
        # 1. Calculate exact scale_pos_weight for this specific endpoint
        # Formula: sum(negative instances) / sum(positive instances)
        neg_count = (y_train[:, i] == 0).sum()
        pos_count = (y_train[:, i] == 1).sum()
        spw = neg_count / pos_count if pos_count > 0 else 1.0
        
        # 2. Initialize XGBoost
        # Using conservative learning rate and tree depth to prevent overfitting on 2058 features
        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,  # Handle class imbalance natively
            eval_metric='auc',
            random_state=42,
            n_jobs=-1,
            tree_method='hist' # Faster training for large feature matrices
        )
        
        # 3. Train
        model.fit(X_train, y_train[:, i])
        models[col] = model
        
        # 4. Evaluate with Missing-Data Mask
        valid_idx = ~mask_test[col].values
        y_true_valid = y_test[valid_idx, i]
        
        if len(np.unique(y_true_valid)) > 1:
            proba = model.predict_proba(X_test[valid_idx])[:, 1]
            auc = roc_auc_score(y_true_valid, proba)
            auc_scores.append(auc)
            logger.info(f"{col}: AUC = {auc:.4f} | scale_pos_weight = {spw:.2f}")
        else:
            logger.warning(f"{col}: Skipped evaluation (single class in valid test split)")
            auc_scores.append(np.nan)

    mean_auc = np.nanmean(auc_scores)
    logger.info(f"==================================================")
    logger.info(f"XGBOOST MEAN AUC-ROC: {mean_auc:.4f} (Baseline was: 0.8101)")
    logger.info(f"==================================================")
    
    return models, mean_auc

if __name__ == "__main__":
    # 1. Load Data
    X, y_raw = load_data()
    
    # 2. Feature Engineering: Add Outlier Z-scores (2056 -> 2058 features)
    X = add_outlier_features(X, '../data/zinc_stats.json')
    logger.info(f"Final Feature Matrix shape: {X.shape}")
    
    # 3. Train Models
    xgb_models, mean_auc = train_xgboost_multi_task(X, y_raw)
    
    # 4. Save artifacts for Day 2 Afternoon (Hyperparameter Tuning) & Day 3 (SHAP)
    os.makedirs('../models', exist_ok=True)
    joblib.dump(xgb_models, '../models/xgb_multi_task_v1.pkl')
    logger.info("Saved XGBoost models to models/xgb_multi_task_v1.pkl")