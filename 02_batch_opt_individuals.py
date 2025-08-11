import os
import subprocess
from pathlib import Path

def run_xtb_calculations(input_dir, output_dir):
    """
    Runs a two-step xtb calculation using ABSOLUTE PATHS for robustness.
    1. Geometry optimization using GFN2-xTB.
    2. If successful, runs Hessian, ESP, and property calculations.
    """
    # Use resolve() to get the absolute path of the directories
    input_dir_abs = Path(input_dir).resolve()
    output_dir_abs = Path(output_dir).resolve()
    
    os.makedirs(output_dir_abs, exist_ok=True)
    
    for file in input_dir_abs.glob("*.xyz"):
        name = file.stem
        workdir = output_dir_abs / name
        os.makedirs(workdir, exist_ok=True)

        # --- Step 1: Geometry Optimization ---
        # The initial xyz file is already an absolute path from glob()
        print(f"[~] Running Optimization for {name}")
        opt_command = [
            "xtb",
            str(file),  # Pass the absolute path to the input file
            "--opt",
            "--gfn", "2"
        ]
        
        opt_result = subprocess.run(
            opt_command,
            cwd=workdir, # Run xtb from within the dedicated molecule folder
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8'
        )

        log_file_path = workdir / "xtb_full.log"
        with open(log_file_path, "w") as log_file:
            log_file.write("--- GEOMETRY OPTIMIZATION ---\n")
            log_file.write(opt_result.stdout)
            if opt_result.stderr:
                log_file.write("\n--- STDERR (Optimization) ---\n")
                log_file.write(opt_result.stderr)

        # --- Step 2: Check for Convergence and Run Further Calculations ---
        # Define the absolute path to the optimized geometry file
        optimized_xyz_path = workdir / "xtbopt.xyz"

        if "GEOMETRY OPTIMIZATION CONVERGED" in opt_result.stdout and optimized_xyz_path.exists():
            print(f"[✓] Optimized: {name}")

            print(f"[~] Running Hessian & Properties for {name}")
            props_command = [
                "xtb",
                str(optimized_xyz_path), # Pass the absolute path to the optimized file
                "--hess",
                "--esp",
                "--pop",
                "--wbo",
                "--dipole"
            ]

            props_result = subprocess.run(
                props_command,
                cwd=workdir, # Also run this from the same directory
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8'
            )

            with open(log_file_path, "a") as log_file:
                log_file.write("\n\n--- HESSIAN, ESP & PROPERTIES ---\n")
                log_file.write(props_result.stdout)
                if props_result.stderr:
                    log_file.write("\n--- STDERR (Properties) ---\n")
                    log_file.write(props_result.stderr)
            
            if "normal termination of xtb" in props_result.stdout:
                print(f"[✓] Properties Calculated: {name}")
            else:
                print(f"[!] Property calculation FAILED for {name}. Check log.")

        else:
            if not optimized_xyz_path.exists():
                print(f"[!] Optimization FAILED for {name}: 'xtbopt.xyz' not created.")
            else:
                print(f"[!] Optimization FAILED for {name}: Did not converge.")

if __name__ == "__main__":
    # Process the Hydrogen Bond Donors
    run_xtb_calculations(
        input_dir="01_structures/HBD",
        output_dir="02_optimized/HBD"
    )
    # Process the Hydrogen Bond Acceptors
    run_xtb_calculations(
        input_dir="01_structures/HBA",
        output_dir="02_optimized/HBA"
    )