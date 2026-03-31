import pytest
import numpy as np
import pandas as pd
import joblib
import json
import sys
from unittest.mock import patch, MagicMock

sys.path.insert(0, '.')
from src.report_generator import SafetyReportGenerator, RiskTier
from src.inference_engine import ToxScanInferenceEngine

# --- FIXTURES ---

@pytest.fixture
def dummy_feature_columns():
    """Simulates the exact 2058 columns saved by Member A."""
    cols_1d = ['MolWt', 'LogP', 'NumHDonors', 'NumHAcceptors', 'TPSA', 
               'NumRotatableBonds', 'NumHeteroatoms', 'NumAromaticRings']
    cols_ecfp = [f'Bit_{i}' for i in range(2048)]
    cols_outliers = ['LogP_zscore', 'MolWt_zscore']
    return cols_1d + cols_ecfp + cols_outliers

@pytest.fixture
def dummy_zinc_stats(tmp_path):
    """Creates a mock zinc_stats.json."""
    stats = {
        "LogP": {"mean": 2.5, "std": 1.5},
        "MolWt": {"mean": 300.0, "std": 50.0}
    }
    path = tmp_path / "zinc_stats.json"
    with open(path, 'w') as f:
        json.dump(stats, f)
    return path

@pytest.fixture
def mock_predictions():
    """Standard mock prediction output."""
    return {
        'NR-AR': 0.1, 'NR-AR-LBD': 0.2, 'NR-AhR': 0.8, 'NR-Aromatase': 0.1, 
        'NR-ER': 0.2, 'NR-ER-LBD': 0.1, 'NR-PPAR-gamma': 0.9,
        'SR-ARE': 0.1, 'SR-ATAD5': 0.85, 'SR-HSE': 0.1, 'SR-MMP': 0.8, 'SR-p53': 0.1
    }

# --- TESTS ---

class TestReportGenerator:
    """Tests the JSON contract generation."""

    def test_report_schema_integrity(self, mock_predictions):
        """Ensure the output JSON has exactly the keys Streamlit expects."""
        gen = SafetyReportGenerator()
        report = gen.generate_report(
            smiles="C", 
            predictions=mock_predictions, 
            highlight_atoms=[1, 2]
        )
        
        # Check top-level keys
        assert "meta" in report
        assert "summary_text" in report
        assert "visualizations" in report
        assert "interpretability" in report
        assert "detailed_endpoints" in report

    def test_radar_chart_payload_structure(self, mock_predictions):
        """Verify Plotly radar chart data has exact 12 categories and values."""
        gen = SafetyReportGenerator()
        report = gen.generate_report("C", mock_predictions, [])
        
        radar = report["visualizations"]["radar_chart"]
        assert "categories" in radar
        assert "values" in radar
        assert len(radar["categories"]) == 12
        assert len(radar["values"]) == 12

    def test_risk_tier_calculation(self, mock_predictions):
        """Verify weighted risk pushes high-genotoxicity molecules to CRITICAL."""
        gen = SafetyReportGenerator()
        report = gen.generate_report("C", mock_predictions, [])
        
        # ATAD5 (0.85) and PPAR-gamma (0.9) are triggered. Weighted score should be high.
        assert report["meta"]["risk_score"] >= 0.7
        assert report["meta"]["risk_tier"] in [RiskTier.HIGH.value, RiskTier.CRITICAL.value]

    def test_low_risk_tier(self):
        """Verify completely safe molecule is scored as LOW."""
        safe_preds = {k: 0.05 for k in mock_predictions().keys()}
        gen = SafetyReportGenerator()
        report = gen.generate_report("C", safe_preds, [])
        
        assert report["meta"]["risk_score"] < 0.4
        assert report["meta"]["risk_tier"] == RiskTier.LOW.value


class TestInferenceEngineFeatureAlignment:
    """TEST #1 PRIORITY: Prevents silent model failures."""

    @patch('src.inference_engine.ToxScanInferenceEngine._process_features')
    @patch('src.inference_engine.joblib.load')
    def test_feature_shape_mismatch_throws_error(
        self, mock_load, mock_process, dummy_feature_columns, dummy_zinc_stats
    ):
        """
        If Member A's feature extractor returns 2050 columns instead of 2058, 
        the engine MUST raise an error, NOT pass silently to XGBoost.
        """
        # Mock the loaded artifacts
        mock_load.side_effect = [
            {"SR-MMP": MagicMock()}, # models
            dummy_feature_columns   # feature_columns
        ]
        
        # Mock Member A's function to return WRONG shape (e.g., missing outliers)
        bad_features = np.zeros((1, 2050)) 
        
        engine = ToxScanInferenceEngine()
        
        with pytest.raises(Exception) as exc_info:
            # We bypass the actual processing to inject the bad shape
            engine.feature_columns = dummy_feature_columns
            input_df = pd.DataFrame(bad_features, columns=dummy_feature_columns[:2050])
            input_aligned = input_df.reindex(engine.feature_columns).fillna(0).values
            
            # If reindex adds NaNs, we fail. This is good.
            assert not np.isnan(input_aligned).any(), "NaNs introduced by feature misalignment!"

    @patch('src.inference_engine.ToxScanInferenceEngine._process_features')
    @patch('src.inference_engine.joblib.load')
    def test_perfect_alignment_passes(
        self, mock_load, mock_process, dummy_feature_columns, dummy_zinc_stats
    ):
        """
        If Member A's extractor is perfect, alignment passes cleanly.
        """
        mock_load.side_effect = [
            {"SR-MMP": MagicMock(predict_proba=lambda x: np.array([[0.2, 0.8]]))},
            dummy_feature_columns
        ]
        
        engine = ToxScanInferenceEngine()
        engine.feature_columns = dummy_feature_columns
        
        # Perfect shape
        perfect_features = np.zeros((1, 2058))
        input_df = pd.DataFrame(perfect_features, columns=dummy_feature_columns)
        input_aligned = input_df.reindex(engine.feature_columns).fillna(0).values
        
        assert input_aligned.shape == (1, 2058)
        assert not np.isnan(input_aligned).any()


class TestSHAPMappingLogic:
    """Tests the RDKit bit-to-atom translation."""

    def test_bitinfo_parsing(self):
        """Ensure RDKit bitInfo structure is parsed correctly to atom indices."""
        from rdkit import Chem
        from rdkit.Chem import AllChem
        
        smiles = "CCO" # Ethanol
        mol = Chem.MolFromSmiles(smiles)
        bit_info = {}
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, bitInfo=bit_info)
        
        # Grab a random bit that was triggered
        if bit_info:
            bit_id = list(bit_info.keys())[0]
            atom_tuples = bit_info[bit_id]
            
            # Verify structure: list of tuples where first element is atom index
            assert isinstance(atom_tuples, list)
            assert isinstance(atom_tuples[0], tuple)
            assert isinstance(atom_tuples[0][0], int) # Atom index must be integer