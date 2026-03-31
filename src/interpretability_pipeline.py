import pandas as pd
import numpy as np
import shap
import joblib
import json
import logging
import os
from typing import Dict, List, Tuple, Optional
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from feature_engineering import process_molecule

# Member A's rendering function (Assuming it's imported or defined here)
def draw_molecule_with_highlights(smiles: str, highlight_atoms: List[int], img_size: Tuple[int, int] = (400, 400)):
    """Renders molecule with red highlighted atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not highlight_atoms: 
        return Draw.MolToImage(mol, size=img_size) if mol else None
    
    AllChem.Compute2DCoords(mol)
    return Draw.MolToImage(
        mol, 
        size=img_size, 
        highlightAtoms=highlight_atoms, 
        highlightColor=(1, 0.3, 0.3) # Light red
    )

class ToxScanInterpreter:
    def __init__(self, model_path: str, feature_pipeline_path: str, zinc_stats_path: str):
        self.models = joblib.load(model_path)
        # Load feature pipeline metadata (columns used during training) to ensure alignment
        self.feature_columns = joblib.load(feature_pipeline_path) 
        with open(zinc_stats_path, 'r') as f:
            self.zinc_stats = json.load(f)
            
        self.toxicity_columns = [
            'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
        ]
        
        # We need a dummy dataset to initialize the SHAP TreeExplainer properly
        # In a real MLOps setup, we'd save a background dataset. 
        self._init_shap_explainer()

    def _init_shap_explainer(self):
        logging.info("Initializing SHAP TreeExplainer on background data...")
        # We grab the first model (e.g., SR-MMP) to set up the explainer structure
        dummy_model = list(self.models.values())[0]
        # Create a zero-array of the correct shape to represent a "neutral" baseline
        background = np.zeros((1, len(self.feature_columns)))
        self.explainer = shap.TreeExplainer(dummy_model, data=background)

    def _extract_features_single(self, smiles: str) -> Optional[pd.Series]:
        """Recreates the exact feature row used during training."""
        raw = process_molecule(smiles, self.zinc_stats)
        if raw is None:
            return None
        # Drop smiles key if present
        if 'smiles' in raw:
            del raw['smiles']
        # Align to training columns
        aligned = pd.Series(raw).reindex(self.feature_columns, fill_value=0)
        return aligned

    def _map_bits_to_atoms(self, smiles: str, top_bits: List[int]) -> List[int]:
        """Maps ECFP4 bit IDs to actual atom indices in the molecule."""
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return []
        
        bit_info = {}
        # Generate fingerprint and capture which atoms triggered which bits
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048, bitInfo=bit_info)
        
        toxic_atoms = set()
        for bit in top_bits:
            if bit in bit_info:
                # bit_info[bit] returns list of tuples: (atom_center_idx, radius, ...)
                for atom_tuple in bit_info[bit]:
                    toxic_atoms.add(atom_tuple[0])
                    
        return list(toxic_atoms)

    def predict_and_explain(self, smiles: str, threshold: float = 0.7) -> Dict:
        """
        Master orchestration function.
        Returns predictions, risk score, and visualization image.
        """
        # 1. Feature Extraction (Stubbed - assumes Member A's pipeline is called)
        features = self._extract_features_single(smiles)
        if features is None:
            return {"error": "Invalid SMILES"}

        X_input = features.values.reshape(1, -1)
        
        # 2. Multi-Task Inference
        predictions = {}
        high_risk_endpoints = []
        
        for col in self.toxicity_columns:
            prob = self.models[col].predict_proba(X_input)[0][1]
            predictions[col] = float(prob)
            if prob >= threshold:
                high_risk_endpoints.append(col)

        # 3. Local SHAP Explanation (Only if high risk detected)
        highlight_atoms = []
        if high_risk_endpoints:
            # Calculate SHAP values for this single prediction
            shap_values = self.explainer.shap_values(X_input)[0]
            
            # Find which ECFP bits pushed the prediction HIGHER (positive SHAP values)
            # ECFP bits are named 'FP_0' to 'FP_2047' in feature_columns
            ecfp_indices = [i for i, col in enumerate(self.feature_columns) if col.startswith('FP_')]
            
            # Get SHAP scores for only the ECFP bits
            ecfp_shap_vals = shap_values[ecfp_indices]
            
            # Get top 5 most positively contributing bits
            top_local_bit_indices = np.argsort(ecfp_shap_vals)[-5:]
            top_bits = [int(self.feature_columns[i].split('_')[1]) for i in top_local_bit_indices]
            
            # Map to atoms
            highlight_atoms = self._map_bits_to_atoms(smiles, top_bits)

        # 4. Visualization Generation
        mol_image = draw_molecule_with_highlights(smiles, highlight_atoms)
        
        # 5. Risk Aggregation
        risk_score = np.mean(list(predictions.values()))

        return {
            "smiles": smiles,
            "predictions": predictions,
            "risk_score": risk_score,
            "high_risk_endpoints": high_risk_endpoints,
            "highlighted_image": mol_image
        }

if __name__ == "__main__":
    # Execution Test
    interpreter = ToxScanInterpreter(
        model_path='../models/xgb_multi_task_v1.pkl',
        feature_pipeline_path='../models/feature_columns.pkl',
        zinc_stats_path='../data/zinc_stats.json'
    )
    
    # Test on a known toxicophore (e.g., a nitro-aromatic compound)
    test_toxic_smiles = "O=[N+]([O-])c1ccccc1" # Nitrobenzene
    result = interpreter.predict_and_explain(test_toxic_smiles, threshold=0.5)
    
    if "error" not in result:
        print(f"Molecule: {result['smiles']}")
        print(f"Overall Risk: {result['risk_score']:.2f}")
        print(f"High Risk Pathways: {result['high_risk_endpoints']}")
        
        if result['highlighted_image']:
            os.makedirs('../outputs', exist_ok=True)
            result['highlighted_image'].save('../outputs/test_toxicophore_highlight.png')
            print("Saved highlighted image to ../outputs/")
    else:
        print(result['error'])