# src/data_audit.py
import pandas as pd
import numpy as np
import os
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define paths
RAW_DATA_PATH = '../data/tox21.csv'
CLEAN_DATA_PATH = '../data/cleaned_tox21.csv'

def load_and_audit_data(filepath):
    """
    Industry-grade data loading function with integrity checks.
    """
    print(f"--- Starting Data Audit for {filepath} ---")
    
    # 1. Load Data
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print(f"❌ Error: File not found at {filepath}")
        return None

    # 2. Check Column Integrity (SMILES + 12 Targets)
    expected_targets = [
        'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 
        'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 
        'SR-HSE', 'SR-MMP', 'SR-p53'
    ]
    
    missing_cols = [col for col in expected_targets if col not in df.columns]
    if missing_cols:
        print(f"⚠️ Warning: Missing expected toxicity targets: {missing_cols}")
    
    if 'smiles' not in df.columns:
        print("❌ Critical Error: 'smiles' column is missing!")
        return None

    # 3. Analyze Missing Values (The "Sparsity" Problem)
    print("\n--- Missing Value Analysis ---")
    missing_counts = df.isnull().sum()
    missing_percentage = (missing_counts / len(df)) * 100
    
    for col in expected_targets:
        pct = missing_percentage.get(col, 0)
        print(f"Target: {col} | Missing: {pct:.2f}%")

    # 4. SMILES Validity Check (Crucial for Cheminformatics)
    print("\n--- SMILES Validity Check ---")
    invalid_smiles_count = 0
    valid_indices = []

    for idx, smile in enumerate(df['smiles']):
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            invalid_smiles_count += 1
        else:
            valid_indices.append(idx)
            
    print(f"Total Records: {len(df)}")
    print(f"Valid SMILES: {len(valid_indices)}")
    print(f"Invalid SMILES found: {invalid_smiles_count}")
    
    if invalid_smiles_count > 0:
        print("⚠️ Recommendation: Filter invalid SMILES before feature engineering.")

    return df, valid_indices

# Execute the pipeline
if __name__ == "__main__":
    df_raw, valid_idx = load_and_audit_data(RAW_DATA_PATH)
    
    if df_raw is not None:
        # Save cleaned version (filtering invalid SMILES immediately)
        df_clean = df_raw.iloc[valid_idx].reset_index(drop=True)
        df_clean.to_csv(CLEAN_DATA_PATH, index=False)
        print(f"\n✅ Cleaned data saved to {CLEAN_DATA_PATH}")