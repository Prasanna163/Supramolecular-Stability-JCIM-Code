import os
import subprocess
from contextlib import contextmanager

# ==============================================================================
# --- LOCAL CONFIGURATION (EDIT THIS PATH if needed) ---
# ==============================================================================

# Set the FULL, absolute path to your ORCA executable.
ORCA_COMMAND = "/home/noetherium/orca_6_1_0_linux_x86-64_shared_openmpi418/orca"

# ==============================================================================
# --- Helper Function (No need to edit) ---
# ==============================================================================

@contextmanager
def change_dir(destination):
    """A safe context manager for changing directories."""
    try:
        cwd = os.getcwd()
        os.chdir(destination)
        yield
    finally:
        os.chdir(cwd)

# ==============================================================================
# --- Main Runner Logic (with Skip Functionality) ---
# ==============================================================================

def main():
    """Finds and runs all 'orca.inp' files in subdirectories sequentially,
       skipping any jobs where an 'orca.out' file already exists."""
       
    print("=================================================")
    print("===  Starting Local ORCA Benchmark Runner   ===")
    print("=================================================")
    
    start_dir = os.getcwd()

    # --- Create a list of all jobs to run ---
    jobs_to_run = []
    for root, dirs, files in os.walk(start_dir):
        if "orca.inp" in files:
            jobs_to_run.append(root)
    
    total_jobs = len(jobs_to_run)
    if total_jobs == 0:
        print("\n[WARNING] No 'orca.inp' files found in any subdirectories.")
        print("Please ensure this script is inside the '10_ORCA_Validation' directory.")
        return
        
    print(f"\nFound {total_jobs} ORCA jobs to process.\n")

    # --- Run the jobs one by one ---
    for i, job_dir in enumerate(sorted(jobs_to_run)):
        job_number = i + 1
        
        # --- NEW: Check if the output file already exists ---
        output_file_path = os.path.join(job_dir, "orca.out")
        if os.path.exists(output_file_path):
            print("-------------------------------------------------")
            print(f"--- Skipping Job {job_number}/{total_jobs} ('orca.out' found) ---")
            print(f"Directory: {job_dir}")
            print("-------------------------------------------------")
            continue  # This command skips to the next iteration of the loop
        
        # If the output file does not exist, run the job
        with change_dir(job_dir):
            print("-------------------------------------------------")
            print(f"--- Running Job {job_number}/{total_jobs} ---")
            print(f"Directory: {job_dir}")
            print("-------------------------------------------------")

            try:
                # Run the ORCA calculation and redirect output to orca.out
                with open("orca.out", "w") as outfile:
                    subprocess.run(
                        [ORCA_COMMAND, "orca.inp"],
                        stdout=outfile,
                        stderr=subprocess.STDOUT,
                        check=True # Raise an error if ORCA exits with a non-zero status
                    )
                print(f"\n[SUCCESS] Job {job_number}/{total_jobs} completed successfully.")

            except subprocess.CalledProcessError:
                print(f"\n[ERROR] Job {job_number}/{total_jobs} failed. ORCA returned a non-zero exit code.")
                print("        Check the 'orca.out' file in the directory for details.")
            except Exception as e:
                print(f"\n[ERROR] An unexpected error occurred while running job {job_number}/{total_jobs}: {e}")
    
    print()
    print("=================================================")
    print("All local ORCA jobs have been processed.")
    print("=================================================")

if __name__ == "__main__":
    main()