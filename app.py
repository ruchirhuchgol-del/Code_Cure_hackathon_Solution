# app.py
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys
from rdkit import Chem
from rdkit.Chem import Draw
from PIL import Image

# 1. Setup Path for imports
sys.path.insert(0, '.')

# 2. Import the Inference Engine
from src.inference_engine import get_engine

# 3. Page Configuration (MUST be the first Streamlit command)
st.set_page_config(
    page_title="ToxScan AI - Drug Toxicity Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DEMO MOLECULE DROPDOWN (New Feature) ---
# Pre-loaded examples for easy demoing
demo_molecules = {
    "Select an Example...": "",
    "Aspirin (Common Drug)": "CC(=O)Oc1ccccc1C(=O)O",
    "Nitrobenzene (Toxicophore Alert)": "O=[N+]([O-])c1ccccc1",
    "Caffeine (Stimulant)": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Paracetamol (Analgesic)": "CC(=O)Nc1ccc(O)cc1",
    "Custom": ""
}

# Sidebar Selectbox
st.sidebar.header("🧪 Input Molecule")
selected_demo = st.sidebar.selectbox("Load Example Molecule", list(demo_molecules.keys()))

# Dynamic Text Input: If a demo is selected, use it; otherwise allow typing
default_smiles = demo_molecules[selected_demo]
# If user switches to 'Custom', keep the old input or empty
if selected_demo == "Custom":
    smiles_input = st.sidebar.text_input("Enter SMILES String", "CC(=O)Oc1ccccc1C(=O)O")
else:
    smiles_input = st.sidebar.text_input("Enter SMILES String", default_smiles)

# --- Caching & Loading ---
@st.cache_resource
def load_ml_engine():
    return get_engine()

# --- COLD START UI (New Feature) ---
# This block runs only once when the app starts
loading_status = st.status("Initializing ToxScan AI...", expanded=True)
loading_status.write("🧠 Loading 12 XGBoost toxicity models...")
engine = load_ml_engine()
loading_status.write("🔬 Loading SHAP interpretability engines...")
loading_status.update(label="ToxScan AI Ready!", state="complete", expanded=False)

# --- MAIN LAYOUT ---
st.title("🛡️ ToxScan: Drug Toxicity Prediction Platform")
st.markdown("**Analyze molecular structures for potential toxicity pathways and identify toxicophores.**")
st.markdown("---")

# --- MODE SELECTION ---
analysis_mode = st.sidebar.radio("Select Mode:", ["Single Molecule", "Batch Processing"])

# =============================================================================
# MODE 1: SINGLE MOLECULE
# =============================================================================
if analysis_mode == "Single Molecule":
    analyze_btn = st.sidebar.button("Predict Toxicity", type="primary")

    col1, col2, col3 = st.columns([1, 1.5, 1])

    if analyze_btn:
        with st.spinner("Analyzing molecular structure..."):
            result = engine.run_prediction(smiles_input)
            
            if "error" in result:
                st.error(result["error"])
            else:
                # --- COLUMN 1: Molecular Structure (With Fallback) ---
                with col1:
                    st.subheader("Molecular Structure")
                    
                    mol_img = result.get("molecule_image")
                    
                    # ULTIMATE FALLBACK RENDERER
                    # If the engine failed to generate the image, we draw a basic one here.
                    if mol_img is None:
                        try:
                            mol = Chem.MolFromSmiles(smiles_input)
                            if mol:
                                # Create a basic image without highlights
                                mol_img = Draw.MolToImage(mol, size=(400, 400))
                            else:
                                mol_img = None
                        except:
                            mol_img = None

                    if mol_img is not None:
                        st.image(mol_img, caption=f"SMILES: {result['meta']['smiles']}")
                        if result.get('interpretability', {}).get('has_toxicophores'):
                            st.warning("⚠️ Red regions indicate identified toxicophores.")
                        else:
                            st.success("✅ No major toxicophores identified.")
                    else:
                        st.warning("Could not render molecule image.")

            # --- COLUMN 2: Radar Chart ---
            with col2:
                st.subheader("Toxicity Pathway Profile")
                radar_data = result["visualizations"]["radar_chart"]
                
                fig = go.Figure(data=go.Scatterpolar(
                    r=radar_data["values"],
                    theta=radar_data["categories"],
                    fill='toself',
                    line_color='rgb(99, 102, 241)',
                    opacity=0.7
                ))
                
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=False,
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)

            # --- COLUMN 3: Metrics & Summary ---
            with col3:
                st.subheader("Risk Assessment")
                st.metric("Overall Risk Score", f"{result['meta']['risk_score']:.2%}")
                st.metric("Risk Tier", result['meta']['risk_tier'])
                st.markdown("### Analysis Summary")
                st.info(result["summary_text"])

# =============================================================================
# MODE 2: BATCH PROCESSING
# =============================================================================
elif analysis_mode == "Batch Processing":
    st.info("Upload a CSV file with a 'smiles' column to analyze multiple compounds.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            
            if 'smiles' not in input_df.columns:
                st.error("CSV must contain a 'smiles' column.")
            else:
                st.write(f"**Loaded {len(input_df)} molecules.** Preview:")
                st.dataframe(input_df.head())
                
                if st.button("Run Batch Prediction"):
                    progress_bar = st.progress(0)
                    status_text = st.text("Extracting features & predicting...")
                    
                    # Call the Vectorized Method
                    results_df = engine.run_batch_prediction(input_df['smiles'].tolist())
                    
                    progress_bar.progress(100)
                    
                    if not results_df.empty:
                        st.success(f"Batch Analysis Complete! Processed {len(results_df)} valid molecules.")
                        st.dataframe(results_df)
                        
                        # Download Button
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Results as CSV",
                            data=csv,
                            file_name='toxscan_batch_results.csv',
                            mime='text/csv'
                        )
                    else:
                        st.error("No valid molecules found in the uploaded file.")
                    
        except Exception as e:
            st.error(f"Error processing file: {e}")