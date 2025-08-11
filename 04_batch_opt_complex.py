import os
import subprocess
from pathlib import Path

# --- Configuration ---
input_dir = Path("03_combinations").resolve()
output_base = Path("04_complex_opt").resolve()
output_base.mkdir(exist_ok=True)

def run_xtb_complex_calculation(mol2_file: Path):
    """
    Performs a robust, two-step xtb calculation for a given complex.
    1. Converts .mol2 to .xyz.
    2. Runs geometry optimization.
    3. If converged, runs a separate properties calculation on the optimized structure.
    """
    complex_name = mol2_file.stem
    workdir = output_base / complex_name
    workdir.mkdir(parents=True, exist_ok=True)

    # --- Step 0: Convert .mol2 to a starting .xyz file ---
    initial_xyz_path = workdir / "input.xyz"
    conversion_cmd = [
        "obabel", "-imol2", str(mol2_file), "-oxyz", "-O", str(initial_xyz_path)
    ]
    try:
        subprocess.run(conversion_cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"[!] Obabel conversion failed for {complex_name}: {e.stderr.decode()}")
        return

    # --- Step 1: Geometry Optimization ---
    print(f"[~] Running Optimization for {complex_name}")
    opt_command = [
        "xtb",
        str(initial_xyz_path.name), # Use the relative name, as cwd is set
        "--opt", "normal",
        "--gfn", "2",
        "--chrg", "0"
    ]
    
    opt_result = subprocess.run(
        opt_command,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    # Write the first part of the log file
    log_file_path = workdir / "xtb_full.log"
    with open(log_file_path, "w", encoding='utf-8') as log_file:
        log_file.write(f"--- GEOMETRY OPTIMIZATION for {complex_name} ---\n")
        log_file.write(opt_result.stdout)
        if opt_result.stderr:
            log_file.write("\n--- STDERR (Optimization) ---\n")
            log_file.write(opt_result.stderr)

    # --- Step 2: Check for Convergence and Run Property Calculations ---
    optimized_xyz_path = workdir / "xtbopt.xyz"

    if "GEOMETRY OPTIMIZATION CONVERGED" in opt_result.stdout and optimized_xyz_path.exists():
        print(f"[✓] Optimized: {complex_name}")
        print(f"[~] Running Hessian & Properties for {complex_name}")

        # Define the second command to run on the *optimized* structure
        props_command = [
            "xtb",
            str(optimized_xyz_path.name), # Run on 'xtbopt.xyz'
            "--hess",
            "--esp",
            "--pop",
            "--wbo",
            "--dipole",
            "--molden"
        ]

        props_result = subprocess.run(
            props_command,
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8'
        )

        # Append the properties calculation output to the same log file
        with open(log_file_path, "a", encoding='utf-8') as log_file:
            log_file.write("\n\n--- HESSIAN, ESP & PROPERTIES ---\n")
            log_file.write(props_result.stdout)
            if props_result.stderr:
                log_file.write("\n--- STDERR (Properties) ---\n")
                log_file.write(props_result.stderr)
        
        if "normal termination of xtb" in props_result.stdout:
            print(f"[✓] Properties Calculated: {complex_name}")
        else:
            print(f"[!] Property calculation FAILED for {complex_name}. Check log.")
    else:
        print(f"[!] Optimization FAILED for {complex_name}. Check log for details.")

def main():
    mol2_files = list(input_dir.glob("*.mol2"))
    print(f"[~] Found {len(mol2_files)} complexes to process.")

    for mol2_file in mol2_files:
        try:
            run_xtb_complex_calculation(mol2_file)
        except Exception as e:
            print(f"[!] A critical error occurred processing {mol2_file.name}: {e}")

    print("\n[✓] All complex processing attempts complete.")

if __name__ == "__main__":
    main()