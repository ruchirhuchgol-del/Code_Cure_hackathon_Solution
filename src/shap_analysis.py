import pandas as pd
import numpy as np
import shap
import joblib
import json
import logging
from typing import List, Tuple, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# We will generalize this to extract top bits for ANY endpoint
TOXICITY_COLUMNS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
]

def add_outlier_features(X: pd.DataFrame, stats_path: str) -> pd.DataFrame:
    """Replicated here for module independence."""
    with open(stats_path, 'r') as f:
        zinc_stats = json.load(f)
    X['LogP_zscore'] = (X['LogP'] - zinc_stats['LogP_mean']) / zinc_stats['LogP_std']
    X['MolWt_zscore'] = (X['MolWt'] - zinc_stats['MolWt_mean']) / zinc_stats['MolWt_std']
    return X

def get_global_toxicophore_bits(
    model_path: str, 
    feature_path: str, 
    zinc_stats_path: str, 
    target_endpoint: str = 'SR-MMP', 
    top_n: int = 15
) -> List[int]:
    """
    Identifies the top N most toxic ECFP4 bits globally for a specific endpoint.
    Returns a list of integer bit IDs.
    """
    logger.info(f"Calculating global SHAP values for {target_endpoint}...")
    
    # 1. Load artifacts
    models = joblib.load(model_path)
    X = pd.read_csv(feature_path)
    X = add_outlier_features(X, zinc_stats_path)
    
    # Prevent data leakage & object type errors
    drop_cols = ['smiles', 'mol_id'] + TOXICITY_COLUMNS
    drop_cols = [c for c in drop_cols if c in X.columns]
    X = X.drop(columns=drop_cols)
    
    model = models[target_endpoint]
    
    # 2. Setup SHAP on a sample to save time
    explainer = shap.TreeExplainer(model)
    X_sample = X.sample(n=1000, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    # 3. Isolate ECFP bits and calculate mean absolute impact
    ecfp_cols = [col for col in X_sample.columns if col.startswith('FP_')]
    ecfp_indices = [X_sample.columns.get_loc(col) for col in ecfp_cols]
    
    # Slice SHAP values to ONLY look at ECFP bits
    ecfp_shap = shap_values[:, ecfp_indices]
    mean_abs_shap = np.mean(np.abs(ecfp_shap), axis=0)
    
    # 4. Sort and extract top N Bit IDs
    top_local_indices = np.argsort(mean_abs_shap)[-top_n:]
    top_bit_ids = [int(ecfp_cols[i].split('_')[1]) for i in top_local_indices]
    
    logger.info(f"Top {top_n} toxicophore bits for {target_endpoint}: {top_bit_ids}")
    return top_bit_ids

if __name__ == "__main__":
    # Execution script
    TOP_BITS = get_global_toxicophore_bits(
        model_path='../models/xgb_multi_task_v1.pkl',
        feature_path='../data/features_tox21.csv',
        zinc_stats_path='../data/zinc_stats.json',
        target_endpoint='SR-MMP',
        top_n=15
    )
    
    # Save these top bits to a JSON for the local predictor to use
    with open('../models/global_toxic_bits_SR-MMP.json', 'w') as f:
        json.dump({"top_bits": TOP_BITS}, f)
    
    logger.info("Saved global toxic bits to ../models/global_toxic_bits_SR-MMP.json")