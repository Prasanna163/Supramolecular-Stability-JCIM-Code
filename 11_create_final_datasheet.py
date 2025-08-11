import pandas as pd
import os
from tqdm import tqdm

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================
# Input file with your calculated SNCI and SCDI scores
RESULTS_CSV_PATH = '07_results/FINAL_SCORES_FROM_CSV.csv'

# The folder where you just collected all the renamed .xyz files
GEOMETRY_DIR = 'final_geometries_for_submission'

# The name of the final, clean CSV file we will create
OUTPUT_CSV_FILE = 'final_project_datasheet.csv'

# ==============================================================================
# --- MAIN SCRIPT ---
# ==============================================================================
def main():
    """
    Combines the main results data with the list of final geometry filenames
    to create a clean, final project datasheet.
    """
    print("--- Creating Final Project Datasheet ---")
    
    # --- Step 1: Load the main results file ---
    try:
        df_results = pd.read_csv(RESULTS_CSV_PATH)
    except FileNotFoundError:
        print(f"[FATAL ERROR] Results file not found: {RESULTS_CSV_PATH}")
        return
        
    print(f"Loaded {len(df_results)} complexes from the results file.")

    # --- Step 2: Check if the geometry folder exists ---
    if not os.path.isdir(GEOMETRY_DIR):
        print(f"[FATAL ERROR] Geometry directory not found: {GEOMETRY_DIR}")
        print("Please run the 'collect_final_geometries.py' script first.")
        return

    # --- Step 3: Loop through the results and build the new dataset ---
    final_data = []
    
    for index, row in tqdm(df_results.iterrows(), total=len(df_results), desc="Building Final Datasheet"):
        complex_name = row['Complex'].strip()
        
        # Define the expected filename for the geometry
        geometry_filename = f"{complex_name}.xyz"
        full_geometry_path = os.path.join(GEOMETRY_DIR, geometry_filename)
        
        # Check if the corresponding geometry file actually exists
        if os.path.exists(full_geometry_path):
            # Split the complex name into HBD and HBA
            try:
                hbd_name, hba_name = complex_name.split('--')
            except ValueError:
                # Skip if the name format is unexpected
                continue

            # Create the new row for our final CSV
            new_row = {
                'HBD_Name': hbd_name.strip(),
                'HBA_Name': hba_name.strip(),
                'Geometry_Filename': geometry_filename,
                'SNCI_Score': row['SNCI'],
                'SCDI_Score': row['SCDI'],
                'Binding_Energy_kcal_mol': row['Binding_Energy (kcal/mol)']
            }
            final_data.append(new_row)

    if not final_data:
        print("\n[ERROR] No matching geometries were found. The output file was not created.")
        return
        
    # --- Step 4: Create and save the final DataFrame ---
    final_df = pd.DataFrame(final_data)
    final_df.to_csv(OUTPUT_CSV_FILE, index=False, float_format='%.6f')

    print("\n--- Summary ---")
    print(f"Successfully processed and included {len(final_df)} complexes.")
    print(f"\nFinal project datasheet saved to: {OUTPUT_CSV_FILE}")

if __name__ == "__main__":
    main()