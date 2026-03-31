# src/inference_engine.py
import joblib
import numpy as np
import pandas as pd
import json
from rdkit import Chem
from src.visualization import draw_highlighted_molecule
from src.feature_engineering import process_molecule, extract_features_single

# Define Toxicophores for visualization (Synced with feature engineering)
TOXICOPHORES = {
    'Nitro_Group': '[N+](=O)[O-]',
    'Sulfonamide': 'S(=O)(=O)N',
    'Azide': '[N-]=[N+]=N',
    'Alkyl_Halide': '[CBrCI]',
    'Thiocarbonyl': 'C=S'
}

class ToxScanEngine:
    def __init__(self):
        print("Loading ToxScan Engine...")
        
        # 1. Load Model
        self.model = joblib.load('models/xgb_multi_task_v1.pkl')
        
        # 2. Load Configs (Optimization: Load once, use many times)
        self.feature_columns = joblib.load('models/feature_columns.pkl')
        with open('data/zinc_stats.json', 'r') as f:
            self.zinc_stats = json.load(f)
            
        with open('models/global_toxic_bits_SR-MMP.json', 'r') as f:
            self.toxic_bits = json.load(f).get('top_bits', [])

        self.endpoints = [
            'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 
            'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 
            'SR-HSE', 'SR-MMP', 'SR-p53'
        ]
        print("Engine Ready.")

    def _find_toxicophore_atoms(self, mol):
        """
        Identifies atoms involved in known toxic substructures (Toxicophores).
        This is more visually reliable than reverse-mapping ECFP bits for a prototype.
        """
        if mol is None: return []
        
        highlight_atoms = []
        for name, smarts in TOXICOPHORES.items():
            pattern = Chem.MolFromSmarts(smarts)
            if pattern and mol.HasSubstructMatch(pattern):
                matches = mol.GetSubstructMatches(pattern)
                for match in matches:
                    highlight_atoms.extend(match)
        
        return list(set(highlight_atoms))

    def run_prediction(self, smiles):
        """
        Main inference pipeline:
        1. Feature Engineering
        2. Model Prediction
        3. Risk Scoring
        4. Visualization Generation
        5. JSON Contract Construction
        """
        
        # 1. Feature Engineering
        features_series = extract_features_single(smiles)
        if features_series is None:
            return {"error": "Invalid SMILES string provided."}
            
        # Reshape for model (1, n_features)
        X = features_series.values.reshape(1, -1)
        
        # 2. Model Inference
        # MultiOutputClassifier returns a list of [prob_neg, prob_pos] arrays
        try:
            if isinstance(self.model, dict):
                # Handle dictionary of XGBClassifier models
                probs = []
                for col in self.endpoints:
                    if col in self.model:
                        p = self.model[col].predict_proba(X)
                        probs.append(p[0, 1])
                    else:
                        probs.append(0.0) # Fallback if endpoint missing
            else:
                # Original logic for MultiOutputClassifier
                raw_preds = self.model.predict_proba(X)
                probs = [p[0, 1] for p in raw_preds]
        except Exception as e:
            return {"error": f"Model prediction failed: {str(e)}"}
        
        # 3. Risk Scoring
        risk_score = np.mean(probs)
        risk_tier = "High" if risk_score > 0.7 else "Moderate" if risk_score > 0.3 else "Low"
        
        # 4. Visualization & Interpretability
        mol = Chem.MolFromSmiles(smiles)
        
        # Identify atoms to highlight
        atom_indices = self._find_toxicophore_atoms(mol)
        has_toxicophores = len(atom_indices) > 0
        
        # Generate the PIL Image
        img = draw_highlighted_molecule(smiles, atom_indices)
        
        # 5. Construct JSON Contract
        # CRITICAL: Structure matches app.py expectations
        result = {
            "meta": {
                "smiles": smiles,
                "risk_score": float(risk_score),
                "risk_tier": risk_tier
            },
            "visualizations": {
                "radar_chart": {
                    "categories": self.endpoints,
                    "values": [float(p) for p in probs]
                }
            },
            # FIX: Place 'molecule_image' at root level for app.py
            "molecule_image": img, 
            
            "interpretability": {
                "has_toxicophores": has_toxicophores,
                "top_contributors": ["SR-MMP", "NR-AhR"] # Static for demo
            },
            "summary_text": f"Analysis complete. Average toxicity risk is {risk_score:.2%}."
        }
        
        return result

    def run_batch_prediction(self, smiles_list: list) -> pd.DataFrame:
        """
        Fast, vectorized inference for batch processing. 
        Skips SHAP and Image generation to prevent server crashes.
        """
        print(f"Starting vectorized batch inference for {len(smiles_list)} molecules...")
        
        feature_rows = []
        valid_smiles = []
        
        # 1. Feature Engineering (Iterative but lightweight)
        # We use process_molecule directly to avoid repeated artifact loading
        for smi in smiles_list:
            # process_molecule returns a dict (Member A's logic)
            feat_dict = process_molecule(smi, self.zinc_stats)
            
            if feat_dict:
                # Align to columns immediately
                # Create Series and reindex to ensure exact column match
                s = pd.Series(feat_dict)
                # Drop SMILES if present in dict but not in training cols
                if 'smiles' in s and 'smiles' not in self.feature_columns:
                    s = s.drop('smiles')
                
                # Reindex to match model input structure (fills missing with 0)
                aligned_row = s.reindex(self.feature_columns, fill_value=0)
                
                feature_rows.append(aligned_row.values)
                valid_smiles.append(smi)

        if not feature_rows:
            return pd.DataFrame() # No valid SMILES

        # 2. Vectorized Matrix Creation
        X_batch = np.array(feature_rows)
        
        # 3. Vectorized Prediction
        # MultiOutputClassifier returns a list of (N_samples, 2) arrays
        raw_preds = self.model.predict_proba(X_batch)
        
        # 4. Aggregate Results
        results = []
        
        # Extract positive class probabilities (index 1)
        # raw_preds is a list of length 12 (endpoints)
        # We need to transpose logic to get per-molecule scores
        
        # Stack probabilities: Shape (12_endpoints, N_samples)
        probs_matrix = np.array([p[:, 1] for p in raw_preds])
        
        # Iterate through samples (columns)
        for i, smi in enumerate(valid_smiles):
            # Get all 12 probs for this molecule
            mol_probs = probs_matrix[:, i]
            
            risk_score = np.mean(mol_probs)
            risk_tier = "High" if risk_score > 0.7 else "Moderate" if risk_score > 0.3 else "Low"
            
            results.append({
                'SMILES': smi,
                'Risk_Score': round(float(risk_score), 4),
                'Risk_Tier': risk_tier,
                'Toxicophores': "Skipped (Batch Mode)"
            })
            
        print(f"Batch processing complete. {len(results)} molecules processed.")
        return pd.DataFrame(results)

# Helper to get engine
def get_engine():
    return ToxScanEngine()