import pandas as pd
import numpy as np
import warnings
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy import stats

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')

# ==============================================================================
# --- CONFIGURATION: SET YOUR FILE PATHS HERE ---
# ==============================================================================
RESULTS_CSV_PATH = '07_results/FINAL_SCORES_FROM_CSV.csv'
HBD_INPUT_CSV = '00_inputs/HBD.csv'
HBA_INPUT_CSV = '00_inputs/HBA.csv'
DESCRIPTOR_FILE = '3d_descriptors_final.csv'
DFT_BENCHMARK_FILE = '07_results/dft_vs_xtb_final_benchmark_filtered.csv'
OUTPUT_DIR = 'final_manuscript_figures'

class SupramolecularAnalysis:
    """
    Final comprehensive analysis class for supramolecular stability data.
    Loads real data and performs automated data-driven analysis.
    """
    
    def __init__(self, hbd_file, hba_file, results_file, descriptor_file, dft_file):
        """Initialize with real data files and perform all processing."""
        print("Initializing data-driven analysis...")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self.data, self.tsne_data = self.load_and_process_data(hbd_file, hba_file, results_file)
        self.molecular_descriptors = self.load_descriptors(descriptor_file)
        self.dft_data = self.load_dft_data(dft_file)
    
    def load_and_process_data(self, hbd_file, hba_file, results_file):
        """Loads all data and performs automated clustering to define 'types'."""
        try:
            df_results = pd.read_csv(results_file)
            # Standardize column names on load
            df_results.columns = [col.strip() for col in df_results.columns]
        except FileNotFoundError as e:
            print(f"FATAL ERROR: Could not find results file. {e}"); exit()
        
        df_results[['HBD_Name', 'HBA_Name']] = df_results['Complex'].str.split('--', expand=True)

        print("Performing automated clustering of HBAs based on interaction fingerprints...")
        hba_fingerprint_matrix = df_results.pivot_table(index='HBA_Name', columns='HBD_Name', values='SNCI').fillna(0)

        scaler = StandardScaler()
        scaled_fingerprints = scaler.fit_transform(hba_fingerprint_matrix)

        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(hba_fingerprint_matrix)-1), max_iter=1000, metric='cosine')
        tsne_results = tsne.fit_transform(scaled_fingerprints)
        
        dbscan = DBSCAN(eps=0.5, min_samples=2)
        clusters = dbscan.fit_predict(tsne_results)
        
        hba_type_map = {name: f'Cluster {c}' if c != -1 else 'Outlier' for name, c in zip(hba_fingerprint_matrix.index, clusters)}
        df_results['HBA_Type'] = df_results['HBA_Name'].map(hba_type_map)
        df_results['HBD_Type'] = "HBD"
        
        df_results['SNCI_norm'] = (df_results['SNCI'] - df_results['SNCI'].min()) / (df_results['SNCI'].max() - df_results['SNCI'].min())
        df_results['sTotal'] = np.sqrt((0.5 * df_results['SNCI_norm'])**2 + (0.5 * df_results['SCDI'])**2)
        
        snci_median = df_results['SNCI_norm'].median()
        scdi_median = df_results['SCDI'].median()
        def assign_quadrant(row):
            if row['SNCI_norm'] >= snci_median and row['SCDI'] >= scdi_median: return 'Golden Quadrant'
            elif row['SNCI_norm'] < snci_median and row['SCDI'] >= scdi_median: return 'Global Stabilizers'
            elif row['SNCI_norm'] < snci_median and row['SCDI'] < scdi_median: return 'Unstable'
            else: return 'Local Champions'
        df_results['Archetype'] = df_results.apply(assign_quadrant, axis=1)
        
        tsne_data = pd.DataFrame(tsne_results, columns=['tsne1', 'tsne2'], index=hba_fingerprint_matrix.index)
        tsne_data['HBA_Type'] = tsne_data.index.map(hba_type_map)

        print("Data loading and automated clustering complete.")
        return df_results, tsne_data

    def load_descriptors(self, descriptor_file):
        try:
            df = pd.read_csv(descriptor_file)
            if 'complex_name' not in df.columns and len(df.columns) > 0:
                df.rename(columns={df.columns[0]: 'complex_name'}, inplace=True)
            return df
        except FileNotFoundError:
            print(f"Warning: 3D descriptor file '{descriptor_file}' not found. ML analysis will be skipped.")
            return None

    def load_dft_data(self, dft_file):
        try:
            return pd.read_csv(dft_file)
        except FileNotFoundError:
            print(f"Warning: DFT benchmark file '{dft_file}' not found. DFT validation plot will be skipped.")
            return None

    def plot_stability_phase_space(self):
        print("Generating Stability Phase Space plot...")
        plt.figure(figsize=(10, 8))
        colors = {'Local Champions': '#EE7733', 'Global Stabilizers': '#33BBEE', 'Golden Quadrant': '#009988', 'Unstable': '#EE3377'}
        sns.scatterplot(data=self.data, x='SNCI_norm', y='SCDI', hue='Archetype', hue_order=colors.keys(), palette=colors.values(), alpha=0.7, s=30, edgecolor=None)
        plt.axvline(x=self.data['SNCI_norm'].median(), color='black', linestyle='--', alpha=0.7)
        plt.axhline(y=self.data['SCDI'].median(), color='black', linestyle='--', alpha=0.7)
        plt.xlabel('Topological Stability ($S_{NCI, norm}$)', fontsize=14)
        plt.ylabel('Global Electrostatic Stability ($S_{CDI}$)', fontsize=14)
        plt.title('Stability Phase Space for Supramolecular Complexes', fontsize=16)
        plt.legend(title='Stability Archetype', loc='lower right')
        plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_1_Phase_Space.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_dft_validation(self):
        if self.dft_data is None: return
        print("Generating DFT validation plot...")
        plt.figure(figsize=(8, 8))
        r_val = self.dft_data['BE_xtb_sp_on_dft_geom'].corr(self.dft_data['BE_dft'])
        mae = (self.dft_data['BE_xtb_sp_on_dft_geom'] - self.dft_data['BE_dft']).abs().mean()
        plt.scatter(self.dft_data['BE_xtb_sp_on_dft_geom'], self.dft_data['BE_dft'], s=100, alpha=0.8, color='steelblue', edgecolors='k')
        lims = [min(plt.xlim()[0], plt.ylim()[0]) - 1, max(plt.xlim()[1], plt.ylim()[1]) + 1]
        plt.plot(lims, lims, 'r--', alpha=0.8, linewidth=2, label='Ideal Fit (y=x)')
        plt.xlabel('GFN2-xTB Binding Energy on DFT Geometry (kcal/mol)', fontsize=14)
        plt.ylabel('PBEh-3c DFT Binding Energy (kcal/mol)', fontsize=14)
        plt.title('GFN2-xTB vs. DFT Benchmark Correlation', fontsize=16)
        plt.text(0.05, 0.95, f'$r = {r_val:.2f}$\nMAE = {mae:.2f} kcal/mol', transform=plt.gca().transAxes, fontsize=14, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_2_DFT_Validation.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def run_ml_analysis(self):
        if self.molecular_descriptors is None: return
        print("Starting Machine Learning analysis for SNCI...")
        
        # --- CORRECTED MERGE LOGIC ---
        # Rename descriptor column to 'Complex' to match the main data frame
        self.molecular_descriptors.rename(columns={'complex_name': 'Complex'}, inplace=True)
        # Use correct target column names 'Complex' and 'SNCI'
        data_for_ml = self.molecular_descriptors.merge(self.data[['Complex', 'SNCI']], on='Complex', how='inner')
        
        X = data_for_ml.drop(columns=['Complex', 'SNCI'])
        y = data_for_ml['SNCI']
        # --- END OF CORRECTION ---
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = HuberRegressor().fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"Huber Regressor (3D Descriptors) on SNCI: Test R² = {r2:.4f}, Test MAE = {mae:.4f}")
        plt.figure(figsize=(8, 8))
        plt.scatter(y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='k')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('Actual $S_{NCI}$ Score', fontsize=14)
        plt.ylabel('Predicted $S_{NCI}$ Score', fontsize=14)
        plt.title('3D Descriptor Model Performance for $S_{NCI}$', fontsize=16)
        plt.text(0.05, 0.95, f'$R^2 = {r2:.2f}$\nMAE = {mae:.4f}', transform=plt.gca().transAxes, fontsize=14, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        plt.grid(True)
        plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_3_ML_3D_Validation.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_chemical_space_tsne(self):
        print("Generating t-SNE Chemical Space plot...")
        plt.figure(figsize=(12, 10))
        sns.scatterplot(data=self.tsne_data, x='tsne1', y='tsne2', hue='HBA_Type', palette='viridis', alpha=0.9, s=80, edgecolor='k', linewidth=0.5)
        plt.xlabel('t-SNE Component 1', fontsize=14)
        plt.ylabel('t-SNE Component 2', fontsize=14)
        plt.title('Data-Driven Clustering of HBA Chemical Space', fontsize=16)
        plt.legend(title='HBA Cluster ID', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.5)
        plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_4_Chemical_Space_tSNE.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def generate_comprehensive_report(self):
        print("\n" + "="*80 + "\nSUPRAMOLECULAR STABILITY ANALYSIS REPORT\n" + "="*80 + "\n")
        print("--- DATASET OVERVIEW ---")
        print(f"Total number of complexes: {len(self.data):,}")
        if self.molecular_descriptors is not None:
            print(f"Number of molecular descriptors: {self.molecular_descriptors.shape[1]-1:,}") # -1 for complex_name
        print("\n--- ARCHETYPE DISTRIBUTION ---")
        print((self.data['Archetype'].value_counts(normalize=True) * 100).round(1).to_string())
        print("\n--- DESCRIPTOR STATISTICS ---")
        print(self.data[['SCDI', 'SNCI', 'sTotal']].describe().round(3).to_string())
        print("\n" + "="*80 + "\n")

    def save_analysis_results(self):
        self.data.to_csv(os.path.join(OUTPUT_DIR, 'final_analyzed_data.csv'), index=False)
        print(f"Full analysis dataset saved to '{os.path.join(OUTPUT_DIR, 'final_analyzed_data.csv')}'")
        
        self.plot_stability_phase_space()
        self.plot_dft_validation()
        self.run_ml_analysis()
        self.plot_chemical_space_tsne()
        print("\nAll plots saved successfully.")

def main():
    """Main function to run the full analysis pipeline."""
    print("="*80 + "\n      DATA-DRIVEN SUPRAMOLECULAR STABILITY ANALYSIS PIPELINE\n" + "="*80)

    required_files = [RESULTS_CSV_PATH, HBD_INPUT_CSV, HBA_INPUT_CSV, DESCRIPTOR_FILE, DFT_BENCHMARK_FILE]
    if not all(os.path.exists(f) for f in required_files):
        print("\nFATAL ERROR: One or more required input files were not found.")
        for f in required_files:
            if not os.path.exists(f): print(f"  - Missing: {f}")
        return

    # --- CORRECTED POSITIONAL CALL ---
    analyzer = SupramolecularAnalysis(
        HBD_INPUT_CSV,
        HBA_INPUT_CSV,
        RESULTS_CSV_PATH,
        DESCRIPTOR_FILE,
        DFT_BENCHMARK_FILE
    )
    
    analyzer.generate_comprehensive_report()
    analyzer.save_analysis_results()
    
    print("\n" + "="*80)
    print("      ANALYSIS COMPLETE")
    print(f"      All outputs have been saved to the '{OUTPUT_DIR}' directory.")
    print("="*80)

if __name__ == "__main__":
    main()