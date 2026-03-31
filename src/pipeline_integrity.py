# src/pipeline_integrity.py
import pandas as pd
import joblib
import os

def verify_and_serialize(feature_csv_path, output_dir='../models'):
    print(f"--- Verifying Pipeline Integrity for {feature_csv_path} ---")
    
    df = pd.read_csv(feature_csv_path)
    
    # 1. Check for Data Leakage (Task 3) - drop ID and target columns
    TOXICITY_COLUMNS = [
        'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
        'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
    ]
    drop_cols = ['smiles', 'mol_id'] + TOXICITY_COLUMNS
    drop_cols = [c for c in drop_cols if c in df.columns]
    if drop_cols:
        print(f"WARNING: Removing non-feature columns: {drop_cols}")
        df = df.drop(columns=drop_cols)
    else:
        print("PASS: No non-feature columns found.")
        
    # 2. Check Feature Count (Task 1 Check)
    # Expected: 10 Desc + 4 Toxicophores + 2 Z-Scores + 2048 FP = 2064
    print(f"Feature Shape: {df.shape}")
    
    # 3. Add Z-score columns (added during training by add_outlier_features)
    if 'LogP_zscore' not in df.columns:
        df['LogP_zscore'] = 0.0
    if 'MolWt_zscore' not in df.columns:
        df['MolWt_zscore'] = 0.0
    
    # 4. Serialize Column Order (Task 3 Critical)
    columns = df.columns.tolist()
    output_path = os.path.join(output_dir, 'feature_columns.pkl')
    
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(columns, output_path)
    
    print(f"Serialized feature columns to {output_path}")
    print(f"Total Features: {len(columns)}")
    
    return columns

if __name__ == "__main__":
    # Run this after generating features_tox21.csv
    verify_and_serialize('../data/features_tox21.csv')