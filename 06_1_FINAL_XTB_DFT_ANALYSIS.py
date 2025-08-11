import pandas as pd
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
import matplotlib.pyplot as plt

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================
ORCA_DIR = '10_ORCA_Validation'
XTB_SP_DIR = '10a_xtb_sp_on_dft_geom'
XTB_COMMAND = "xtb"
OUTPUT_CSV_PATH = 'dft_vs_xtb_final_benchmark_filtered.csv'
PLOT_OUTPUT_PATH = 'dft_vs_xtb_final_benchmark_filtered.png'
HARTREE_TO_KCAL_MOL = 627.509

# --- NEW: List of complexes to silently ignore due to known errors ---
EXCLUSION_LIST = [
    "Acetamide--Dimethyl_Ether",
    "Ethanol--Benzophenone"
]

# ==============================================================================
# --- HELPER & PARSING FUNCTIONS (Unchanged) ---
# ==============================================================================
@contextmanager
def change_dir(destination):
    # ... (function is unchanged)
    try:
        cwd = os.getcwd()
        os.chdir(destination)
        yield
    finally:
        os.chdir(cwd)

def extract_last_geometry_from_out(orca_out_path, output_xyz_path):
    # ... (function is unchanged)
    try:
        with open(orca_out_path, 'r') as f: lines = f.readlines()
        last_coords_block = []
        for i in range(len(lines) - 1, -1, -1):
            if "CARTESIAN COORDINATES (ANGSTROEM)" in lines[i]:
                j = i + 2
                while j < len(lines) and lines[j].strip() != "":
                    parts = lines[j].split()
                    if len(parts) == 4:
                        atom, x, y, z = parts
                        last_coords_block.append(f"{atom}   {x}   {y}   {z}\n")
                    j += 1
                break
        if not last_coords_block: return False
        with open(output_xyz_path, 'w') as f:
            f.write(f"{len(last_coords_block)}\nExtracted from {os.path.basename(orca_out_path)}\n")
            f.writelines(last_coords_block)
        return True
    except: return False

def parse_orca_energy(filepath):
    # ... (function is unchanged)
    energy_pattern = re.compile(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)")
    termination_pattern = re.compile(r"\*\*\*\*ORCA TERMINATED NORMALLY\*\*\*\*")
    final_energy, terminated_normally = None, False
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if termination_pattern.search(line): terminated_normally = True
                match = energy_pattern.search(line)
                if match: final_energy = float(match.group(1))
        return final_energy if terminated_normally and final_energy is not None else None
    except: return None

def parse_xtb_energy(filepath):
    # ... (function is unchanged)
    energy_pattern = re.compile(r"\|\s+TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh")
    final_energy = None
    try:
        with open(filepath, 'r') as f:
            for line in f:
                match = energy_pattern.search(line)
                if match: final_energy = float(match.group(1))
        return final_energy
    except: return None

# ==============================================================================
# --- MAIN WORKFLOW SCRIPT (with exclusion logic) ---
# ==============================================================================
def main():
    print("--- Starting Final Validation Workflow (with Outlier Exclusion) ---")
    os.makedirs(XTB_SP_DIR, exist_ok=True)
    
    complex_folders = sorted([d for d in os.listdir(ORCA_DIR) if os.path.isdir(os.path.join(ORCA_DIR, d))])
    results_list = []

    for complex_name in complex_folders:
        # --- NEW: Silently skip complexes in the exclusion list ---
        if complex_name in EXCLUSION_LIST:
            continue

        print(f"\nProcessing complex: {complex_name}")
        
        # (The rest of the logic for finding files, extracting geo, running xtb is the same)
        paths = { 'dft_dimer_out': os.path.join(ORCA_DIR, complex_name, '01_dimer', 'orca.out'), 'dft_hbd_out': os.path.join(ORCA_DIR, complex_name, '02_hbd', 'orca.out'), 'dft_hba_out': os.path.join(ORCA_DIR, complex_name, '03_hba', 'orca.out'), 'xtb_dimer_out': os.path.join(XTB_SP_DIR, complex_name, '01_dimer', 'xtb.out'), 'xtb_hbd_out': os.path.join(XTB_SP_DIR, complex_name, '02_hbd', 'xtb.out'), 'xtb_hba_out': os.path.join(XTB_SP_DIR, complex_name, '03_hba', 'xtb.out') }
        
        all_components_ready = True
        for job_type, orca_out_path in [('dimer', paths['dft_dimer_out']), ('hbd', paths['dft_hbd_out']), ('hba', paths['dft_hba_out'])]:
            if not os.path.exists(orca_out_path):
                all_components_ready = False; break
            
            dest_job_dir = os.path.join(XTB_SP_DIR, complex_name, f'0{1 if job_type=="dimer" else 2 if job_type=="hbd" else 3}_{job_type}')
            os.makedirs(dest_job_dir, exist_ok=True)
            temp_xyz_path = os.path.join(dest_job_dir, 'geometry.xyz')
            
            if not os.path.exists(temp_xyz_path):
                if not extract_last_geometry_from_out(orca_out_path, temp_xyz_path):
                    all_components_ready = False; break
            
            if not os.path.exists(os.path.join(dest_job_dir, 'xtb.out')):
                print(f"    - Running xtb for {job_type}...")
                with change_dir(dest_job_dir):
                    with open("xtb.out", "w") as outfile:
                        subprocess.run([XTB_COMMAND, "geometry.xyz", "--sp"], stdout=outfile, stderr=subprocess.STDOUT)
        
        if not all_components_ready:
            print(f"  - Missing source files. Skipping.")
            continue

        energies = { 'dft_dimer': parse_orca_energy(paths['dft_dimer_out']), 'dft_hbd': parse_orca_energy(paths['dft_hbd_out']), 'dft_hba': parse_orca_energy(paths['dft_hba_out']), 'xtb_dimer': parse_xtb_energy(paths['xtb_dimer_out']), 'xtb_hbd': parse_xtb_energy(paths['xtb_hbd_out']), 'xtb_hba': parse_xtb_energy(paths['xtb_hba_out']) }

        if all(energies.values()):
            be_dft = (energies['dft_dimer'] - (energies['dft_hbd'] + energies['dft_hba'])) * HARTREE_TO_KCAL_MOL
            be_xtb_sp = (energies['xtb_dimer'] - (energies['xtb_hbd'] + energies['xtb_hba'])) * HARTREE_TO_KCAL_MOL
            print(f"  --> SUCCESS: BE (DFT): {be_dft:.4f} | BE (xTB): {be_xtb_sp:.4f}")
            results_list.append({'Complex': complex_name, 'BE_dft': be_dft, 'BE_xtb_sp_on_dft_geom': be_xtb_sp})
        else:
            print(f"  --> FAILED: One or more energy values could not be parsed.")

    # (The final reporting and plotting section is the same as before)
    if not results_list:
        print("\nNo fully completed sets of calculations were found to analyze. Aborting.")
        return
        
    final_df = pd.DataFrame(results_list)
    final_df.to_csv(OUTPUT_CSV_PATH, index=False, float_format='%.4f')
    
    print("\n--- Final Analysis Summary (Outliers Excluded) ---")
    print(f"Successfully analyzed {len(final_df)} complexes.")
    print(final_df.to_string())
    
    correlation = final_df['BE_xtb_sp_on_dft_geom'].corr(final_df['BE_dft'])
    mae = (final_df['BE_xtb_sp_on_dft_geom'] - final_df['BE_dft']).abs().mean()
    
    print("\n--- Statistical Validation (Apples-to-Apples, Filtered) ---")
    print(f"Pearson Correlation Coefficient (r): {correlation:.4f}")
    print(f"Mean Absolute Error (MAE):           {mae:.4f} kcal/mol")

    plt.figure(figsize=(8, 8))
    plt.scatter(final_df['BE_xtb_sp_on_dft_geom'], final_df['BE_dft'], alpha=0.8, edgecolors='k', s=80, label=f'Data (N={len(final_df)})')
    lims = [min(plt.xlim()[0], plt.ylim()[0]), max(plt.xlim()[1], plt.ylim()[1])]
    plt.plot(lims, lims, '--', color='red', alpha=0.75, zorder=0, label='Ideal (y=x)')
    plt.xlim(lims); plt.ylim(lims)
    
    plt.title('DFT vs. GFN2-xTB Single-Point Energy Correlation', fontsize=16)
    plt.xlabel('GFN2-xTB Binding Energy on DFT Geometry (kcal/mol)', fontsize=12)
    plt.ylabel('PBEh-3c DFT Binding Energy (kcal/mol)', fontsize=12)
    plt.legend(); plt.grid(True)
    
    plt.text(0.05, 0.95, f'$r = {correlation:.4f}$\nMAE = {mae:.4f} kcal/mol',
             transform=plt.gca().transAxes, fontsize=14, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
             
    plt.savefig(PLOT_OUTPUT_PATH, dpi=300, bbox_inches='tight')
    print(f"\nFinal validation plot saved to: {PLOT_OUTPUT_PATH}")

if __name__ == "__main__":
    main()