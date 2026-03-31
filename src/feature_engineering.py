# src/feature_engineering.py
import pandas as pd
import numpy as np
import json
import os
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import DataStructs
from tqdm import tqdm
import joblib

# Constants
TOXICOPHORES = {
    'Nitro_Group': '[N+](=O)[O-]', 'Sulfonamide': 'S(=O)(=O)N', 
    'Azide': '[N-]=[N+]=N', 'Alkyl_Halide': '[CBrCI]'
}
FP_SIZE = 2048

# --- Helper Functions ---

def calculate_basic_descriptors(mol):
    """Standard 1D/2D descriptors."""
    if mol is None: return None
    try:
        return {
            'MolWt': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'TPSA': Descriptors.TPSA(mol),
            'NumHDonors': Descriptors.NumHDonors(mol),
            'NumHAcceptors': Descriptors.NumHAcceptors(mol),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'NumHeteroatoms': Descriptors.NumHeteroatoms(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
            'RingCount': Descriptors.RingCount(mol)
        }
    except: return None

def generate_ecfp(mol):
    """Generates 2048-bit ECFP4."""
    if mol is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=FP_SIZE)
    arr = np.zeros((FP_SIZE,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def check_toxicophores(mol):
    """Binary flags for structural alerts."""
    if mol is None: return None
    flags = {}
    for name, smarts in TOXICOPHORES.items():
        pattern = Chem.MolFromSmarts(smarts)
        flags[f'Toxicophore_{name}'] = int(mol.HasSubstructMatch(pattern))
    return flags

def add_zinc_outliers(feature_dict, zinc_stats):
    """
    Task 1 Requirement: Add LogP and MolWt z-scores based on ZINC250k baseline.
    """
    if zinc_stats is None: return feature_dict
    
    # Calculate Z-Scores
    logp_z = (feature_dict['LogP'] - zinc_stats['LogP_mean']) / zinc_stats['LogP_std']
    molwt_z = (feature_dict['MolWt'] - zinc_stats['MolWt_mean']) / zinc_stats['MolWt_std']
    
    feature_dict['LogP_zscore'] = logp_z
    feature_dict['MolWt_zscore'] = molwt_z
    return feature_dict

# --- Core Processing Function ---

def process_molecule(smiles, zinc_stats=None):
    """
    Master processor: 1D Desc + Toxicophores + ECFP + ZINC Outliers.
    Returns a dictionary ready for DataFrame conversion.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    
    # 1. Basic Descriptors
    desc = calculate_basic_descriptors(mol)
    if desc is None: return None
    
    # 2. Toxicophores
    tox = check_toxicophores(mol)
    
    # 3. ECFP Fingerprints
    ecfp_bits = generate_ecfp(mol)
    
    # Combine
    feature_dict = {'smiles': smiles}
    feature_dict.update(desc)
    feature_dict.update(tox)
    
    # Add Z-Scores (Task 1)
    feature_dict = add_zinc_outliers(feature_dict, zinc_stats)
    
    # Add ECFP bits
    if ecfp_bits is not None:
        for i, bit in enumerate(ecfp_bits):
            feature_dict[f'FP_{i}'] = bit
            
    return feature_dict

# --- Task 3: Single Entry Function for Inference ---

def extract_features_single(smiles, feature_columns_path='models/feature_columns.pkl', zinc_stats_path='data/zinc_stats.json'):
    """
    CRITICAL: Returns a pd.Series with exact 2058 columns aligned to training data.
    Used by the Streamlit app to ensure SHAP gets the right input order.
    """
    # Load column order (Ground Truth)
    feature_order = joblib.load(feature_columns_path)
    
    # Load ZINC stats
    try:
        with open(zinc_stats_path, 'r') as f:
            zinc_stats = json.load(f)
    except:
        zinc_stats = None

    # Extract raw features
    raw_features = process_molecule(smiles, zinc_stats)
    
    if raw_features is None:
        return None
    
    # Create Series with correct index
    # Drop 'smiles' if it exists in raw_features but not in feature_order
    if 'smiles' in raw_features and 'smiles' not in feature_order:
        del raw_features['smiles']
        
    # Align to training columns (fills missing with 0, orders correctly)
    aligned_series = pd.Series(raw_features).reindex(feature_order, fill_value=0)
    
    return aligned_series

# --- Batch Pipeline (For Training) ---

def run_feature_pipeline(input_csv, output_csv, zinc_stats_path):
    print(f"--- Starting Feature Pipeline for {input_csv} ---")
    
    # Load ZINC Stats
    with open(zinc_stats_path, 'r') as f:
        zinc_stats = json.load(f)
        
    df = pd.read_csv(input_csv)
    
    # Process
    feature_list = []
    for smiles in tqdm(df['smiles'], desc="Feature Engineering"):
        feat = process_molecule(smiles, zinc_stats)
        if feat: feature_list.append(feat)
        
    final_df = pd.DataFrame(feature_list)
    
    # Save
    final_df.to_csv(output_csv, index=False)
    print(f"✅ Features saved to {output_csv}. Shape: {final_df.shape}")
    return final_df

if __name__ == "__main__":
    # Example Usage
    pass