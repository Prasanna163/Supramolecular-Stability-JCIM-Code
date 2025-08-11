import os
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, ChemicalFeatures
from rdkit import RDConfig
from openbabel import pybel

# --- Configuration ---
H_BOND_DISTANCE = 2.0  # Target distance in Angstroms for the H---Acceptor bond.

def get_hbond_sites(mol):
    """Identifies hydrogen bond donor and acceptor sites in a molecule."""
    fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)
    feats = factory.GetFeaturesForMol(mol)
    donors, acceptors = [], []
    for feat in feats:
        if feat.GetFamily() == 'Donor': donors.append(feat.GetAtomIds())
        elif feat.GetFamily() == 'Acceptor': acceptors.append(feat.GetAtomIds())
    return donors, acceptors

def update_mol_coords_from_xyz(mol, xyz_file):
    """Updates the coordinates of an RDKit Mol object using an external XYZ file."""
    xyz_mol = Chem.MolFromXYZFile(str(xyz_file))
    if not xyz_mol: return None
    mol.RemoveAllConformers()
    mol.AddConformer(xyz_mol.GetConformer(), assignId=True)
    return mol

def get_rotation_matrix(v1, v2):
    """Calculates the rotation matrix that aligns vector v1 to vector v2."""
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)
    cross_prod = np.cross(v1, v2)
    dot_prod = np.dot(v1, v2)
    if abs(dot_prod) > 0.99999: return np.identity(3) if dot_prod > 0 else -np.identity(3)
    skew = np.array([[0, -cross_prod[2], cross_prod[1]], [cross_prod[2], 0, -cross_prod[0]], [-cross_prod[1], cross_prod[0], 0]])
    return np.identity(3) + skew + np.dot(skew, skew) * ((1 - dot_prod) / (np.linalg.norm(cross_prod)**2))

def align_and_combine(hbd_mol, hba_mol):
    """
    Aligns an HBA to an HBD using a general Center of Mass approach for robust "rough alignment".
    """
    hbd_donors, _ = get_hbond_sites(hbd_mol)
    _, hba_acceptors = get_hbond_sites(hba_mol)

    if not hbd_donors or not hba_acceptors: return None

    # Find a valid (Donor, Hydrogen) pair on the HBD
    hbd_donor_idx, hbd_h_idx = None, None
    for feat in hbd_donors:
        if len(feat) == 2: hbd_donor_idx, hbd_h_idx = feat; break
        elif len(feat) == 1:
            atom = hbd_mol.GetAtomWithIdx(feat[0])
            for n in atom.GetNeighbors():
                if n.GetAtomicNum() == 1: hbd_donor_idx, hbd_h_idx = atom.GetIdx(), n.GetIdx(); break
        if hbd_h_idx is not None: break
    if hbd_h_idx is None: return None

    # Use the first available acceptor site on the HBA
    hba_acceptor_idx = hba_acceptors[0][0]
    
    hbd_conf = hbd_mol.GetConformer()
    hba_conf = hba_mol.GetConformer()

    # --- 1. Define the two vectors for alignment ---
    # HBD Vector: Points from the donor heavy atom to the hydrogen
    h_pos = np.array(hbd_conf.GetAtomPosition(hbd_h_idx))
    donor_pos = np.array(hbd_conf.GetAtomPosition(hbd_donor_idx))
    hbd_vector = h_pos - donor_pos

    # HBA Vector: Points from the molecule's center of mass to the acceptor atom
    acceptor_pos = np.array(hba_conf.GetAtomPosition(hba_acceptor_idx))
    center_of_mass = np.array(AllChem.ComputeCentroid(hba_conf))
    hba_vector = acceptor_pos - center_of_mass

    # --- 2. ROTATION: Align the HBA vector to be anti-parallel to the HBD vector ---
    # This points the HBA's acceptor site towards the HBD's hydrogen
    R = get_rotation_matrix(hba_vector, -hbd_vector)
    
    # Rotate all atoms in the HBA around its center of mass
    for i in range(hba_mol.GetNumAtoms()):
        atom_pos = np.array(hba_conf.GetAtomPosition(i))
        rotated_vec = np.dot(R, atom_pos - center_of_mass)
        hba_conf.SetAtomPosition(i, rotated_vec + center_of_mass)

    # --- 3. TRANSLATION: Move the rotated HBA to the target H-bond distance ---
    rotated_acceptor_pos = np.array(hba_conf.GetAtomPosition(hba_acceptor_idx))
    target_acceptor_pos = h_pos + (hbd_vector / np.linalg.norm(hbd_vector)) * H_BOND_DISTANCE
    translation_vector = target_acceptor_pos - rotated_acceptor_pos
    
    for i in range(hba_mol.GetNumAtoms()):
        current_pos = np.array(hba_conf.GetAtomPosition(i))
        hba_conf.SetAtomPosition(i, current_pos + translation_vector)
        
    return Chem.CombineMols(hbd_mol, hba_mol)

def main():
    # ... (The main function remains exactly the same as the previous version) ...
    hbd_input_dir = Path("01_structures/HBD").resolve()
    hba_input_dir = Path("01_structures/HBA").resolve()
    optimized_dir = Path("02_optimized").resolve()
    output_dir = Path("03_combinations").resolve()
    os.makedirs(output_dir, exist_ok=True)
    print("[~] Starting complex generation with robust Center of Mass alignment...")
    hbd_mol_files = {p.stem: p for p in hbd_input_dir.glob("*.mol")}
    hba_mol_files = {p.stem: p for p in hba_input_dir.glob("*.mol")}
    total_pairs, count, saved_count = len(hbd_mol_files) * len(hba_mol_files), 0, 0

    for hbd_name, hbd_mol_path in hbd_mol_files.items():
        hbd_xyz_path = optimized_dir / "HBD" / hbd_name / "xtbopt.xyz"
        if not hbd_xyz_path.exists(): continue
        hbd_mol = Chem.MolFromMolFile(str(hbd_mol_path), removeHs=False)
        hbd_mol = update_mol_coords_from_xyz(hbd_mol, hbd_xyz_path)
        if not hbd_mol: continue

        for hba_name, hba_mol_path in hba_mol_files.items():
            count += 1
            hba_xyz_path = optimized_dir / "HBA" / hba_name / "xtbopt.xyz"
            if not hba_xyz_path.exists(): continue
            hba_mol = Chem.MolFromMolFile(str(hba_mol_path), removeHs=False)
            hba_mol = update_mol_coords_from_xyz(hba_mol, hba_xyz_path)
            if not hba_mol: continue
            
            print(f"[{count}/{total_pairs}] Combining {hbd_name} + {hba_name}...", end="")
            complex_mol = align_and_combine(Chem.Mol(hbd_mol), Chem.Mol(hba_mol))
            
            if complex_mol:
                complex_name = f"{hbd_name}--{hba_name}"
                output_path = output_dir / f"{complex_name}.mol2"
                sdf_block = Chem.MolToMolBlock(complex_mol)
                ob_mol = pybel.readstring("sdf", sdf_block)
                ob_mol.write("mol2", str(output_path), overwrite=True)
                print(f" -> Saved")
                saved_count += 1
            else:
                print(" -> SKIPPED (Alignment failed)")

    print(f"[✓] Done. Generated {saved_count} complexes in .mol2 format.")

if __name__ == "__main__":
    main()