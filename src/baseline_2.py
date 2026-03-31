"""
Tox21 Multi-Task Toxicity Prediction - COMPLETE PRODUCTION BASELINE
Author: CodeCure Pipeline
Date: March 30, 2026
"""

import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import roc_auc_score
import joblib
import logging
from tqdm import tqdm

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TOXICITY_COLUMNS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
]

def extract_rdkit_descriptors(smiles_series):
    """Vectorized RDKit descriptor extraction"""
    def safe_descriptor(smiles, func):
        mol = Chem.MolFromSmiles(smiles)
        return func(mol) if mol else np.nan
    
    desc_funcs = {
        'MolWt': Descriptors.MolWt,
        'LogP': Descriptors.MolLogP,
        'NumHDonors': Descriptors.NumHDonors,
        'NumHAcceptors': Descriptors.NumHAcceptors,
        'TPSA': Descriptors.TPSA,
        'NumRotatableBonds': Descriptors.NumRotatableBonds,
        'NumHeteroatoms': Descriptors.NumHeteroatoms,
        'NumAromaticRings': Descriptors.NumAromaticRings
    }
    
    X = pd.DataFrame(index=smiles_series.index)
    for name, func in desc_funcs.items():
        X[name] = smiles_series.apply(lambda s: safe_descriptor(s, func))
    
    return X.fillna(0).values

def extract_morgan_fps(smiles_series, radius=2, nBits=1024):
    """Morgan fingerprints as bonus feature set"""
    fps = []
    for smiles in tqdm(smiles_series, desc="Morgan FP"):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits)
            fps.append(np.array(fp))
        else:
            fps.append(np.zeros(nBits))
    return np.array(fps)

if __name__ == "__main__":
    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    # 1. Load data
    logger.info("Loading cleaned_tox21.csv...")
    df = pd.read_csv('../data/cleaned_tox21.csv')
    logger.info(f"Dataset: {df.shape[0]:,} molecules, {len(TOXICITY_COLUMNS)} endpoints")
    
    # Missing value analysis
    missing_mask = df[TOXICITY_COLUMNS].isna()
    logger.info(f"Missing labels: {missing_mask.sum().sum():,} / {missing_mask.size:,} ({missing_mask.mean().mean():.1%})")
    
    # 2. Feature Engineering
    logger.info("Extracting RDKit descriptors...")
    X_desc = extract_rdkit_descriptors(df['smiles'])
    
    X = X_desc  # Baseline only descriptors
    y = df[TOXICITY_COLUMNS].fillna(0).values  # Impute for training
    
    logger.info(f"Features: {X.shape} | Targets: {y.shape}")
    
    # 3. Train/Val Split
    X_train, X_test, y_train, y_test, mask_train, mask_test = train_test_split(
        X, y, missing_mask, test_size=0.2, random_state=42
    )
    
    # 4. Train Multi-Task Model
    logger.info("Training MultiOutput RandomForest...")
    model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=200, 
            max_depth=12, 
            min_samples_split=10,
            random_state=42, 
            n_jobs=-1
        ), n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # 5. Masked Evaluation
    logger.info("Computing masked AUC-ROC...")
    y_pred_proba = model.predict_proba(X_test)
    
    results = {}
    auc_scores = []
    
    for i, endpoint in enumerate(TOXICITY_COLUMNS):
        proba = y_pred_proba[i][:, 1]
        valid_idx = ~mask_test[endpoint].values
        
        if valid_idx.sum() < 10:
            logger.warning(f"{endpoint}: Insufficient valid samples ({valid_idx.sum()})")
            continue
            
        y_true_valid = y_test[valid_idx, i]
        y_pred_valid = proba[valid_idx]
        
        if len(np.unique(y_true_valid)) > 1:
            auc = roc_auc_score(y_true_valid, y_pred_valid)
            auc_scores.append(auc)
            results[endpoint] = {
                'auc': auc, 
                'n_valid': valid_idx.sum(),
                'valid_prevalence': y_true_valid.mean()
            }
            logger.info(f"{endpoint}: AUC={auc:.4f} (n={valid_idx.sum()}, prev={y_true_valid.mean():.1%})")
        else:
            logger.warning(f"{endpoint}: Single class in valid set")
    
    # Final metrics
    mean_auc = np.mean(auc_scores)
    logger.info("="*60)
    logger.info(f"BASELINE MEAN AUC-ROC: {mean_auc:.4f} +/- {np.std(auc_scores):.4f}")
    logger.info(f"Endpoints evaluated: {len(auc_scores)}/{len(TOXICITY_COLUMNS)}")
    logger.info("="*60)
    
    # 6. Save everything
    joblib.dump(model, 'models/baseline_rf_v1.pkl')
    joblib.dump({'results': results, 'mean_auc': mean_auc}, 'reports/baseline_results.pkl')
    
    # 7. Feature importance
    top_model_idx = np.nanargmax([model.estimators_[i].feature_importances_.sum() 
                                 for i in range(len(model.estimators_))])
    importances = model.estimators_[top_model_idx].feature_importances_
    
    feature_names = ['MolWt', 'LogP', 'HBD', 'HBA', 'TPSA', 'RotBonds', 'Heteroatoms', 'AroRings']
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    logger.info("Top features:")
    for _, row in importance_df.head().iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.3f}")
    
    importance_df.to_csv('reports/feature_importance.csv', index=False)
    
    logger.info("Saved: models/baseline_rf_v1.pkl | reports/baseline_results.pkl | feature_importance.csv")
    logger.info("PIPELINE COMPLETE - Ready for Day 2 improvements!")
