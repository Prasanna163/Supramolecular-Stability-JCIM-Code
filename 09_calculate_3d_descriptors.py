import pandas as pd
import numpy as np
import os
from rdkit import Chem
from mordred import Calculator, descriptors
from tqdm import tqdm
import re
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================
MASTER_LIST_FILE = 'master_geometry_list.csv'
DESCRIPTOR_OUTPUT_FILE = '3d_descriptors_final.csv'

# ==============================================================================
# --- HELPER FUNCTIONS ---
# ==============================================================================
def create_geometry_path_map(root_dir):
    path_map = {}
    if not os.path.isdir(root_dir): return None
    for dirname in os.listdir(root_dir):
        if os.path.isdir(os.path.join(root_dir, dirname)):
            key = re.sub(r'[^a-z0-9]', '', dirname.lower())
            path_map[key] = dirname
    return path_map

def find_geometry_path(complex_name, path_map):
    search_key = re.sub(r'[^a-z0-9]', '', complex_name.lower())
    for map_key, folder_name in path_map.items():
        if search_key in map_key or map_key in search_key:
             return folder_name
    return None

def calculate_3d_descriptors_from_mol(mol_filepath):
    """Reads a .mol file and calculates 3D descriptors using mordred."""
    try:
        mol = Chem.MolFromMolFile(mol_filepath, removeHs=False, sanitize=True)
        if mol is None: 
            return None
        calc = Calculator(descriptors, ignore_3D=False)
        # Return as dict instead of Series to avoid issues
        result = calc.pandas([mol], quiet=True).iloc[0]
        return result.to_dict()
    except Exception as e:
        return None

# ==============================================================================
# --- MAIN SCRIPT ---
# ==============================================================================
def main():
    """Main script to calculate and save 3D descriptors."""
    print("--- Phase 1 & 2: Calculating and Saving 3D Descriptors ---")
    
    # Define paths here
    RESULTS_CSV_PATH = '07_results/FINAL_SCORES_FROM_CSV.csv'
    GEOMETRY_ROOT_DIR = '04_complex_opt'
    
    # Curate Master List of .mol Files
    print("\nCreating master list of geometries...")
    try:
        df = pd.read_csv(RESULTS_CSV_PATH)
        geometry_map = create_geometry_path_map(GEOMETRY_ROOT_DIR)
        if geometry_map is None:
            print(f"[FATAL ERROR] Geometry directory not found: {GEOMETRY_ROOT_DIR}")
            return
    except FileNotFoundError:
        print(f"[FATAL ERROR] Results file not found: {RESULTS_CSV_PATH}")
        return

    master_data = []
    for idx, row in df.iterrows():
        complex_name = row['Complex'].strip()
        folder_name = find_geometry_path(complex_name, geometry_map)
        if folder_name:
            mol_path = os.path.join(GEOMETRY_ROOT_DIR, folder_name, 'xtbtopo.mol')
            if os.path.exists(mol_path):
                master_data.append({ 
                    'complex_name': complex_name, 
                    'snci_score': row['SNCI'], 
                    'mol_path': mol_path 
                })
    
    df_master = pd.DataFrame(master_data)
    print(f"Successfully matched {len(df_master)} complexes to their .mol files.")

    # Calculate Descriptors with better error handling
    print("\nCalculating 3D descriptors (this may take several minutes)...")
    
    # Collect all descriptor results
    all_descriptors = []
    failed_indices = []
    
    for idx, mol_path in tqdm(enumerate(df_master['mol_path']), 
                               total=len(df_master), 
                               desc="Calculating Descriptors"):
        desc_dict = calculate_3d_descriptors_from_mol(mol_path)
        if desc_dict is not None:
            all_descriptors.append(desc_dict)
        else:
            all_descriptors.append(None)
            failed_indices.append(idx)
    
    # Filter out failed calculations
    successful_mask = [d is not None for d in all_descriptors]
    num_success = sum(successful_mask)
    num_failed = len(failed_indices)
    
    print(f"\nSuccessfully calculated descriptors for {num_success} complexes.")
    if num_failed > 0:
        print(f"Failed to calculate descriptors for {num_failed} complexes.")
        # Optionally, save failed complexes for debugging
        failed_complexes = df_master.iloc[failed_indices][['complex_name', 'mol_path']]
        failed_complexes.to_csv('failed_complexes.csv', index=False)
        print(f"Saved list of failed complexes to 'failed_complexes.csv'")

    if num_success == 0:
        print("\n[FATAL ERROR] Descriptor calculation failed for all molecules.")
        return

    # Create DataFrame from successful calculations only
    df_master_filtered = df_master[successful_mask].reset_index(drop=True)
    successful_descriptors = [d for d in all_descriptors if d is not None]
    
    # Create descriptor DataFrame
    df_desc = pd.DataFrame(successful_descriptors)
    
    # Convert to numeric and drop columns with any NaN values
    df_desc = df_desc.apply(pd.to_numeric, errors='coerce')
    
    # Before dropping, let's see how many features have NaN
    nan_counts = df_desc.isna().sum()
    features_with_nan = nan_counts[nan_counts > 0]
    if len(features_with_nan) > 0:
        print(f"\nDropping {len(features_with_nan)} features with NaN values")
    
    df_desc.dropna(axis=1, how='any', inplace=True)
    
    # Also drop columns with infinite values
    inf_mask = np.isinf(df_desc).any()
    inf_cols = inf_mask[inf_mask].index.tolist()
    if len(inf_cols) > 0:
        print(f"Dropping {len(inf_cols)} features with infinite values")
        df_desc = df_desc.drop(columns=inf_cols)
    
    # Combine with master data
    final_df = pd.concat([df_master_filtered[['complex_name', 'snci_score']], 
                          df_desc], axis=1)
    
    # Save the final dataset
    final_df.to_csv(DESCRIPTOR_OUTPUT_FILE, index=False)
    print(f"\nSaved {final_df.shape[1]-2} features for {final_df.shape[0]} complexes to: {DESCRIPTOR_OUTPUT_FILE}")
    print("\nWorkflow complete. You can now run the training script.")
    
    # Print some basic statistics
    print("\n--- Summary Statistics ---")
    print(f"Total complexes processed: {len(df_master)}")
    print(f"Successful calculations: {num_success} ({100*num_success/len(df_master):.1f}%)")
    print(f"Failed calculations: {num_failed} ({100*num_failed/len(df_master):.1f}%)")
    print(f"Total features extracted: {df_desc.shape[1]}")

if __name__ == "__main__":
    main()