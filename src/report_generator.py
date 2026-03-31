import numpy as np
import logging
from typing import Dict, List, Tuple, Any
from enum import Enum

logger = logging.getLogger(__name__)

class RiskTier(Enum):
    LOW = "Low Risk"
    MODERATE = "Moderate Risk"
    HIGH = "High Risk"
    CRITICAL = "Critical Risk"

# Logical groupings for UI/Radar Chart display
ENDPOINT_GROUPS = {
    "Nuclear Receptors (NR)": [
        'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 
        'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma'
    ],
    "Stress Response (SR)": [
        'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
    ]
}

# Domain-specific weights for overall risk score (Optional but adds scientific depth)
# E.g., DNA damage (ATAD5, p53) is generally more critical than Aromatase inhibition
RISK_WEIGHTS = {
    'NR-AR': 1.0, 'NR-AR-LBD': 1.0, 'NR-AhR': 1.2, 'NR-Aromatase': 0.8, 
    'NR-ER': 1.0, 'NR-ER-LBD': 1.0, 'NR-PPAR-gamma': 0.9,
    'SR-ARE': 1.0, 'SR-ATAD5': 1.5, 'SR-HSE': 1.0, 'SR-MMP': 1.3, 'SR-p53': 1.5
}

class SafetyReportGenerator:
    def __init__(self, threshold_high: float = 0.7, threshold_moderate: float = 0.4):
        self.thr_high = threshold_high
        self.thr_moderate = threshold_moderate

    def _calculate_aggregated_risk(self, predictions: Dict[str, float]) -> Tuple[float, RiskTier]:
        """Calculate weighted overall risk and assign tier."""
        if not predictions: return 0.0, RiskTier.LOW
        
        # Weighted mean calculation
        weighted_sum = sum(p * RISK_WEIGHTS.get(k, 1.0) for k, p in predictions.items())
        total_weight = sum(RISK_WEIGHTS.get(k, 1.0) for k in predictions.keys())
        weighted_risk = weighted_sum / total_weight
        
        # Tier Classification
        if weighted_risk >= self.thr_high:
            tier = RiskTier.CRITICAL if weighted_risk >= 0.85 else RiskTier.HIGH
        elif weighted_risk >= self.thr_moderate:
            tier = RiskTier.MODERATE
        else:
            tier = RiskTier.LOW
            
        return round(weighted_risk, 4), tier

    def _generate_radar_payload(self, predictions: Dict[str, float]) -> Dict[str, Any]:
        """Format data specifically for Plotly Radar Charts."""
        payload = {"categories": [], "values": []}
        
        for group_name, endpoints in ENDPOINT_GROUPS.items():
            for ep in endpoints:
                payload["categories"].append(ep)
                payload["values"].append(round(predictions.get(ep, 0.0), 3))
                
        return payload

    def _generate_text_summary(self, predictions: Dict[str, float], tier: RiskTier) -> str:
        """Create an automated, human-readable summary."""
        triggered = [k for k, v in predictions.items() if v >= self.thr_high]
        
        if tier == RiskTier.CRITICAL or tier == RiskTier.HIGH:
            summary = f"⚠️ WARNING: High toxicity profile detected. "
            summary += f"Critical activations in: {', '.join(triggered)}. "
            summary += "Further medicinal chemistry optimization is required to reduce these specific assay activities."
        elif tier == RiskTier.MODERATE:
            summary = f"⚗️ MODERATE RISK: Compound shows marginal activity in some pathways. "
            summary += "Consider structural analogs to lower predicted probabilities before proceeding to in-vitro testing."
        else:
            summary = "✅ LOW RISK: Compound falls within acceptable toxicity thresholds across all 12 Tox21 pathways."
            
        return summary

    def generate_report(
        self, 
        smiles: str, 
        predictions: Dict[str, float], 
        highlight_atoms: List[int],
        qed_score: float = None
    ) -> Dict[str, Any]:
        """
        Master function to compile the complete Safety Report JSON.
        """
        logger.info(f"Generating Safety Report for SMILES: {smiles[:20]}...")
        
        risk_score, risk_tier = self._calculate_aggregated_risk(predictions)
        radar_data = self._generate_radar_payload(predictions)
        summary = self._generate_text_summary(predictions, risk_tier)
        
        # Structure individual endpoint statuses
        endpoint_details = []
        for ep, prob in predictions.items():
            status = "Active" if prob >= self.thr_high else ("Marginal" if prob >= self.thr_moderate else "Inactive")
            endpoint_details.append({
                "endpoint": ep,
                "probability": round(prob, 4),
                "status": status
            })

        # Assemble Final JSON Payload
        report = {
            "meta": {
                "smiles": smiles,
                "model_version": "xgb_multi_task_v1",
                "risk_score": risk_score,
                "risk_tier": risk_tier.value,
                "drug_likeness_qed": round(qed_score, 3) if qed_score else None
            },
            "summary_text": summary,
            "interpretability": {
                "highlighted_atoms": highlight_atoms,
                "has_toxicophores": len(highlight_atoms) > 0
            },
            "visualizations": {
                "radar_chart": radar_data
            },
            "detailed_endpoints": endpoint_details
        }
        
        return report

# --- Execution Test ---
if __name__ == "__main__":
    import json
    
    generator = SafetyReportGenerator(threshold_high=0.7, threshold_moderate=0.4)
    
    # Mock data simulating a moderately toxic molecule
    mock_predictions = {
        'NR-AR': 0.12, 'NR-AR-LBD': 0.15, 'NR-AhR': 0.85, 'NR-Aromatase': 0.05, 
        'NR-ER': 0.20, 'NR-ER-LBD': 0.18, 'NR-PPAR-gamma': 0.45,
        'SR-ARE': 0.30, 'SR-ATAD5': 0.88, 'SR-HSE': 0.10, 'SR-MMP': 0.75, 'SR-p53': 0.80
    }
    mock_atoms = [2, 3, 4, 5] # Simulating a nitro-group highlight
    
    report = generator.generate_report(
        smiles="O=[N+]([O-])c1ccccc1",
        predictions=mock_predictions,
        highlight_atoms=mock_atoms,
        qed_score=0.45
    )
    
    # Print pretty JSON to verify schema
    print(json.dumps(report, indent=2))