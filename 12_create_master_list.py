import pandas as pd
import os
import re
from tqdm import tqdm

RESULTS_CSV_PATH = '07_results/FINAL_SCORES_FROM_CSV.csv'
GEOMETRY_ROOT_DIR = '04_complex_opt'
OUTPUT_MASTER_FILE = 'master_geometry_list.csv'

def create_geometry_path_map(root_dir):
    path_map = {}
    if not os.path.isdir(root_dir):
        print(f"[ERROR] Directory not found: {root_dir}")
        return None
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

def main():
    print("--- Creating Master Geometry List ---")
    df = pd.read_csv(RESULTS_CSV_PATH)
    geometry_map = create_geometry_path_map(GEOMETRY_ROOT_DIR)
    if geometry_map is None: return

    master_data = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Matching geometries"):
        complex_name = row['Complex'].strip()
        snci_score = row['SNCI']
        folder_name = find_geometry_path(complex_name, geometry_map)
        if folder_name:
            xyz_path = os.path.join(GEOMETRY_ROOT_DIR, folder_name, 'xtbopt.xyz')
            if os.path.exists(xyz_path):
                master_data.append({
                    'complex_name': complex_name,
                    'snci_score': snci_score,
                    'xyz_path': xyz_path
                })
    
    master_df = pd.DataFrame(master_data)
    master_df.to_csv(OUTPUT_MASTER_FILE, index=False)
    print(f"\nSuccessfully created master file with {len(master_df)} entries: {OUTPUT_MASTER_FILE}")

if __name__ == "__main__":
    main()