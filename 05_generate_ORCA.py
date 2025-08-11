import pandas as pd
import os
import shutil
from contextlib import contextmanager

# ==============================================================================
# --- CONFIGURATION (Verify these paths) ---
# ==============================================================================

CSV_FILE_PATH = '/home/noetherium/mDES_Design/07_results/FINAL_SCORES_FROM_CSV.csv'
HBA_MONOMER_DIR = os.path.join('02_optimized', 'HBA')
HBD_MONOMER_DIR = os.path.join('02_optimized', 'HBD')
COMPLEX_ROOT_DIR = '04_complex_opt'
BENCHMARK_DIR = '10_ORCA_Validation'
OPTIMIZED_XYZ_FILENAME = 'xtbopt.xyz'
NUM_SAMPLES_PER_QUADRANT = 4
NUM_PROCS = 4 

# --- FINAL & DEFINITIVE Templates for ORCA Inputs (Using PBEh-3c) ---
# NOTE: The keyword is simple and includes basis set and dispersion implicitly.
DIMER_TEMPLATE = f"""! PBEh-3c Opt Freq TightSCF

%pal
  nprocs {NUM_PROCS}
end

%coords
  CTyp xyz
  charge 0
  mult 1
  coords
{{coordinate_block}}
  end
end
"""

MONOMER_TEMPLATE = f"""! PBEh-3c TightSCF

%pal
  nprocs {NUM_PROCS}
end

%coords
  CTyp xyz
  charge 0
  mult 1
  coords
{{coordinate_block}}
  end
end
"""
# ==============================================================================
# --- HELPER FUNCTIONS ---
# ==============================================================================

def get_coordinate_block_from_xyz(xyz_filepath):
    """Reads an XYZ file and returns the coordinate section as a string."""
    try:
        with open(xyz_filepath, 'r') as f:
            lines = f.readlines()
        return "".join(lines[2:])
    except FileNotFoundError:
        return None

def find_complex_directory(hbd, hba, root_dir):
    """Robustly finds the complex directory by searching for a folder containing both HBD and HBA names."""
    for dirname in os.listdir(root_dir):
        if os.path.isdir(os.path.join(root_dir, dirname)):
            dir_lower = dirname.lower()
            if hbd.lower() in dir_lower and hba.lower() in dir_lower:
                return dirname
    return None

def select_diverse_complexes(df, num_samples):
    print(f"\n--- Selecting {num_samples*4} Diverse Complexes ---")
    snci_median = df['SNCI'].median()
    scdi_median = df['SCDI'].median()
    print(f"SNCI Median: {snci_median:.4f}, SCDI Median: {scdi_median:.4f}")
    golden_quadrant = df[(df['SNCI'] > snci_median) & (df['SCDI'] > scdi_median)]
    local_champions = df[(df['SNCI'] > snci_median) & (df['SCDI'] <= scdi_median)]
    global_stabilizers = df[(df['SNCI'] <= snci_median) & (df['SCDI'] > scdi_median)]
    unstable_quadrant = df[(df['SNCI'] <= snci_median) & (df['SCDI'] <= scdi_median)]
    golden_samples = golden_quadrant.sample(n=num_samples, random_state=42)
    local_samples = local_champions.sample(n=num_samples, random_state=42)
    global_samples = global_stabilizers.sample(n=num_samples, random_state=42)
    unstable_samples = unstable_quadrant.sample(n=num_samples, random_state=42)
    print(f"Selected {len(golden_samples)} from Golden, {len(local_samples)} from Local, "
          f"{len(global_samples)} from Global, {len(unstable_samples)} from Unstable.")
    return pd.concat([golden_samples, local_samples, global_samples, unstable_samples])

# ==============================================================================
# --- MAIN LOGIC ---
# ==============================================================================

def main():
    print(f"Loading data from {CSV_FILE_PATH}...")
    try:
        df = pd.read_csv(CSV_FILE_PATH)
    except FileNotFoundError:
        print(f"ERROR: '{CSV_FILE_PATH}' not found."); return

    df.columns = df.columns.str.strip()
    df[['HBD', 'HBA']] = df['Complex'].str.split('--', expand=True)

    benchmark_df = select_diverse_complexes(df, NUM_SAMPLES_PER_QUADRANT)
    print("\nSelected complexes for benchmarking:\n" + benchmark_df[['Complex', 'SNCI', 'SCDI']].to_string())

    print(f"\n--- Creating Organized Benchmark Structure in '{BENCHMARK_DIR}' ---")
    if os.path.exists(BENCHMARK_DIR):
        print(f"Warning: Directory '{BENCHMARK_DIR}' already exists. It will be overwritten.")
        shutil.rmtree(BENCHMARK_DIR)
    os.makedirs(BENCHMARK_DIR, exist_ok=True)
    
    for _, row in benchmark_df.iterrows():
        complex_name_csv = row['Complex']
        hbd_name = row['HBD']
        hba_name = row['HBA']
        
        print(f"\nProcessing: {complex_name_csv}")
        
        complex_folder_name = find_complex_directory(hbd_name, hba_name, COMPLEX_ROOT_DIR)
        
        if complex_folder_name is None:
            print(f"  [FATAL ERROR] Could not find complex directory for {hbd_name} and {hba_name}. Skipping.")
            continue
        print(f"  Found matching complex folder: '{complex_folder_name}'")

        src_path_complex = os.path.join(COMPLEX_ROOT_DIR, complex_folder_name, OPTIMIZED_XYZ_FILENAME)
        src_path_hbd = os.path.join(HBD_MONOMER_DIR, hbd_name, OPTIMIZED_XYZ_FILENAME)
        src_path_hba = os.path.join(HBA_MONOMER_DIR, hba_name, OPTIMIZED_XYZ_FILENAME)
        
        coords_complex = get_coordinate_block_from_xyz(src_path_complex)
        coords_hbd = get_coordinate_block_from_xyz(src_path_hbd)
        coords_hba = get_coordinate_block_from_xyz(src_path_hba)
        
        if not all([coords_complex, coords_hbd, coords_hba]):
            print(f"  [ERROR] Failed to read coordinates from one of the source files. Skipping.")
            continue
        print("  [OK] Successfully read coordinates for all species.")

        base_dir = os.path.join(BENCHMARK_DIR, complex_name_csv)
        dir_dimer = os.path.join(base_dir, '01_dimer')
        dir_hbd = os.path.join(base_dir, '02_hbd')
        dir_hba = os.path.join(base_dir, '03_hba')
        
        os.makedirs(dir_dimer, exist_ok=True)
        os.makedirs(dir_hbd, exist_ok=True)
        os.makedirs(dir_hba, exist_ok=True)

        with open(os.path.join(dir_dimer, 'orca.inp'), 'w') as f:
            f.write(DIMER_TEMPLATE.format(coordinate_block=coords_complex))
            
        with open(os.path.join(dir_hbd, 'orca.inp'), 'w') as f:
            f.write(MONOMER_TEMPLATE.format(coordinate_block=coords_hbd))
            
        with open(os.path.join(dir_hba, 'orca.inp'), 'w') as f:
            f.write(MONOMER_TEMPLATE.format(coordinate_block=coords_hba))
            
        print("  [OK] Generated orca.inp files in 01_dimer, 02_hbd, and 03_hba subfolders.")

    print("\n=======================================================")
    print("Benchmark setup complete! Clean directory structure created.")
    print("=======================================================")

if __name__ == '__main__':
    main()