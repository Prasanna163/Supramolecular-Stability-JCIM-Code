import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

def generate_structures(csv_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    for idx, row in df.iterrows():
        name = row['Chemical Name']
        smiles = row['SMILES Code']
        
        mol = Chem.MolFromSmiles(smiles)

        # --- THIS IS THE CRUCIAL NEW CHECK ---
        # If RDKit fails to parse the SMILES, mol will be None.
        if mol is None:
            print(f"[!] Failed to parse SMILES for: {name} ({smiles})")
            continue # Skip to the next row

        mol = Chem.AddHs(mol)
        
        if AllChem.EmbedMolecule(mol) != 0:
            print(f"[!] Embedding failed for {name}")
            continue
        
        AllChem.UFFOptimizeMolecule(mol)

        mol_block = Chem.MolToMolBlock(mol)
        mol_xyz = Chem.MolToXYZBlock(mol)

        safe_name = name.replace(' ', '_').replace('/', '_')

        with open(f"{output_dir}/{safe_name}.mol", "w") as f: f.write(mol_block)
        with open(f"{output_dir}/{safe_name}.xyz", "w") as f: f.write(mol_xyz)
        with open(f"{output_dir}/{safe_name}.pdb", "w") as f:
            f.write(Chem.MolToPDBBlock(mol))

        print(f"[✓] Generated: {name}")

# The __main__ part remains the same
if __name__ == "__main__":
    # HBD
    generate_structures(
        csv_path="00_inputs/HBD.csv",
        output_dir="01_structures/HBD"
    )

    # HBA (if exists)
    hba_csv_file = "00_inputs/HBA.csv"
    if os.path.exists(hba_csv_file):
        generate_structures(
            csv_path=hba_csv_file,
            output_dir="01_structures/HBA"
        )