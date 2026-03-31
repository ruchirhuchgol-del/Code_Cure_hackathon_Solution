# src/visualization.py
import os
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def generate_2d_coords(smiles):
    """
    Ensures a molecule has 2D coordinates for clean visualization.
    Returns an RDKit Mol object or None.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Compute 2D coordinates if not present (standard for drawing)
        AllChem.Compute2DCoords(mol)
        return mol
    except:
        return None

def draw_highlighted_molecule(smiles, atom_indices, size=(400, 400), output_path=None):
    """
    Draws a molecule with specific atoms highlighted in red.
    
    Parameters:
    -----------
    smiles : str
        SMILES string of the molecule.
    atom_indices : list[int]
        List of atom indices to highlight (0-based).
    size : tuple
        Image size in pixels.
    output_path : str, optional
        If provided, saves image to this path.
        
    Returns:
    --------
    PIL.Image.Image or None
        The image object if successful.
    """
    mol = generate_2d_coords(smiles)
    if mol is None:
        print(f"Error: Invalid SMILES provided: {smiles}")
        return None

    # Define colors
    # Default highlight color: Light Red (high visibility)
    highlight_color = (1.0, 0.3, 0.3)  # RGB tuple normalized 0-1
    
    try:
        # Use rdkit.Chem.Draw.MolToImage
        # highlightAtoms expects a tuple or list of atom indices
        img = Draw.MolToImage(
            mol, 
            size=size, 
            highlightAtoms=atom_indices,
            highlightColor=highlight_color,
            fitImage=True
        )
        
        if output_path:
            # Ensure the output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                
            img.save(output_path)
            print(f"Image saved to {output_path}")
            
        return img
        
    except Exception as e:
        print(f"Error drawing molecule: {e}")
        return None

def visualize_molecule_grid(smiles_list, atom_indices_list, mols_per_row=3, size=(300, 300)):
    """
    Generates a grid of molecules for batch visualization (useful for the App).
    """
    mols = []
    highlight_lists = []
    
    for smiles, indices in zip(smiles_list, atom_indices_list):
        mol = generate_2d_coords(smiles)
        if mol:
            mols.append(mol)
            highlight_lists.append(indices)
    
    if not mols:
        return None

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=size,
        highlightAtomLists=highlight_lists,
        highlightColor=(1.0, 0.3, 0.3)
    )
    
    return img

# --- Test / Demo Execution ---
if __name__ == "__main__":
    print("--- Testing Visualization Module ---")
    
    # Test Case 1: Nitrobenzene (Known Toxicophore - Nitro Group)
    smiles_1 = "O=[N+]([O-])c1ccccc1"
    
    # Test Case 2: Aspirin (Safe)
    smiles_2 = "CC(=O)Oc1ccccc1C(=O)O"
    
    # Run the drawer
    print(f"Visualizing Toxicophore in: {smiles_1}")
    
    # For demo: Highlighting the Nitro group (Indices 0, 1, 2)
    toxic_atoms = [0, 1, 2] 
    
    # Ensure assets directory exists for tests
    ASSETS_DIR = '../assets'
    os.makedirs(ASSETS_DIR, exist_ok=True)
    
    img = draw_highlighted_molecule(
        smiles=smiles_1, 
        atom_indices=toxic_atoms,
        output_path=os.path.join(ASSETS_DIR, "demo_toxicophore.png")
    )
    
    if img:
        print("Visualization Test Passed.")
    else:
        print("Visualization Test Failed.")
