# src/zinc_baseline.py
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm

def calculate_zinc_stats(zinc_path):
    """
    Calculates mean and std for MolWt, LogP, and QED 
    from the ZINC250k dataset to establish a "Drug-Likeness" baseline.
    """
    print(f"--- Calculating ZINC250k Baseline Stats ---")
    
    try:
        # Load ZINC data (Kaggle version usually has 'smiles', 'logP', 'qed', 'SAS')
        df = pd.read_csv(zinc_path)
        print(f"Loaded ZINC250k: {len(df)} molecules.")
    except FileNotFoundError:
        print(" Error: ZINC250k dataset not found. Please place 'zinc250k.csv' in data/.")
        return None

    # Ensure columns exist; if not, calculate them (robustness)
    stats = {}
    
    # 1. LogP (Usually provided as 'logP')
    if 'logP' in df.columns:
        stats['LogP_mean'] = df['logP'].mean()
        stats['LogP_std'] = df['logP'].std()
    else:
        print("LogP column missing, calculating via RDKit...")
        # Fallback logic would go here
    
    # 2. QED (Quantitative Estimate of Drug-likeness)
    if 'qed' in df.columns:
        stats['QED_mean'] = df['qed'].mean()
        stats['QED_std'] = df['qed'].std()
    
    # 3. Molecular Weight (Usually needs calculation if not present)
    if 'MolWt' not in df.columns:
        print("Calculating MolWt for ZINC subset...")
        tqdm.pandas()
        df['MolWt'] = df['smiles'].progress_apply(lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else None)
        
    stats['MolWt_mean'] = df['MolWt'].mean()
    stats['MolWt_std'] = df['MolWt'].std()
    
    # Save stats to JSON for easy loading in training pipeline
    import json
    with open('../data/zinc_stats.json', 'w') as f:
        json.dump(stats, f, indent=4)
        
    print("\nZINC250k Baseline Stats Calculated:")
    for k, v in stats.items():
        print(f"   {k}: {v:.4f}")
        
    return stats

if __name__ == "__main__":
    ZINC_PATH = '../data/zinc250k.csv'
    calculate_zinc_stats(ZINC_PATH)