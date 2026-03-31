import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import roc_auc_score
import joblib
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TOXICITY_COLUMNS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
]

def extract_features(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    return {
        'MolWt': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'NumHDonors': Descriptors.NumHDonors(mol),
        'NumHAcceptors': Descriptors.NumHAcceptors(mol),
        'TPSA': Descriptors.TPSA(mol),
        'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
        'NumHeteroatoms': Descriptors.NumHeteroatoms(mol),
        'NumAromaticRings': Descriptors.NumAromaticRings(mol)
    }

if __name__ == "__main__":
    # Ingesting your cleaned pipeline output
    logger.info("Ingesting data/cleaned_tox21.csv from Data Engineering pipeline...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'cleaned_tox21.csv')
    df = pd.read_csv(data_path)
    
    # Create the Missing Value Mask BEFORE imputation
    # True = Missing (will be ignored in eval), False = Valid
    missing_mask = df[TOXICITY_COLUMNS].isna()
    
    # Impute missing targets to 0 for RandomForest fitting
    y_imputed = df[TOXICITY_COLUMNS].fillna(0).values

    features_list = []
    for smiles in tqdm(df['smiles'], desc="Extracting 1D Descriptors"):
        features = extract_features(smiles)
        if features: features_list.append(list(features.values()))
        
    X = np.array(features_list)
    logger.info(f"Feature matrix ready: {X.shape}")

    # Stratified split isn't strictly possible for Multi-Output, using standard split
    X_train, X_test, y_train, y_test = train_test_split(X, y_imputed, test_size=0.2, random_state=42)
    
    # We must also split the mask so we know which test labels to ignore
    _, mask_test = train_test_split(missing_mask, test_size=0.2, random_state=42)

    # Train Baseline
    logger.info("Training Multi-Task Random Forest...")
    baseline_model = MultiOutputClassifier(
        RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    )
    baseline_model.fit(X_train, y_train)

    # Evaluate with Masking Strategy
    logger.info("Evaluating with Missing-Data Masking...")
    y_pred_proba = baseline_model.predict_proba(X_test)
    
    auc_scores = []
    for i, col in enumerate(TOXICITY_COLUMNS):
        # Extract probabilities for the positive class
        proba_active = y_pred_proba[i][:, 1]
        
        # Filter out originally missing values for this specific target
        valid_idx = ~mask_test[col].values
        y_true_valid = y_test[valid_idx, i]
        y_pred_valid = proba_active[valid_idx]
        
        # Only calculate if we have both classes in the valid test set
        if len(np.unique(y_true_valid)) > 1:
            auc = roc_auc_score(y_true_valid, y_pred_valid)
            auc_scores.append(auc)
            logger.info(f"{col}: AUC = {auc:.4f} (Evaluated on {valid_idx.sum()} samples)")
        else:
            logger.warning(f"{col}: Skipped (Only 1 class present in valid test split)")
            auc_scores.append(np.nan)

    mean_auc = np.nanmean(auc_scores)
    logger.info(f"==================================================")
    logger.info(f"BASELINE MEAN AUC-ROC: {mean_auc:.4f}")
    logger.info(f"==================================================")
    
    # Serialize for Day 2 comparison
    model_dir = os.path.join(base_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(baseline_model, os.path.join(model_dir, 'baseline_rf_v1.pkl'))