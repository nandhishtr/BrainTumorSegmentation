import os
import nibabel as nib
import matplotlib.pyplot as plt
import argparse

def visualize_all_modalities(patient_dir, slice_idx=None):
    # Expected file suffixes
    modalities = ['flair', 't1', 't1ce', 't2', 'seg']
    images = {}
    
    patient_id = os.path.basename(patient_dir)
    
    for mod in modalities:
        file_path = os.path.join(patient_dir, f"{patient_id}_{mod}.nii")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{mod} file not found: {file_path}")
        images[mod] = nib.load(file_path).get_fdata()
    
    # Use middle slice if not provided
    if slice_idx is None:
        slice_idx = images['flair'].shape[2] // 2
    
    # Plot all slices side by side
    plt.figure(figsize=(15, 5))
    for i, mod in enumerate(modalities):
        plt.subplot(1, 5, i + 1)
        plt.imshow(images[mod][:, :, slice_idx].T, cmap="gray" if mod != 'seg' else "nipy_spectral", origin="lower")
        plt.title(mod.upper())
        plt.axis('off')
    
    plt.suptitle(f"Patient: {patient_id} | Slice: {slice_idx}", fontsize=14)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize all modalities for a BRATS patient")
    parser.add_argument("patient_dir", type=str, help="Path to the patient's directory (e.g. BRATS-3D-UNet/data/test/BraTS19_2013_5_1)")
    
    args = parser.parse_args()
    
    visualize_all_modalities(args.patient_dir)
