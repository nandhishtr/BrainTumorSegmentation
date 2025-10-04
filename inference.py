import os
import nibabel as nib
import numpy as np
import torch
import matplotlib.pyplot as plt
from data_processing import BRATSDataModule
from model import UNet3D

def run_test_inference(data_root, model_path, output_dir, max_patients=5):
    """Run inference on test data using BRATSDataModule"""
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = UNet3D(in_channels=4, out_channels=4)
    
    if not os.path.exists(model_path):
        print(f"Model file {model_path} does not exist!")
        return
    
    # Load state dict
    state_dict = torch.load(model_path, map_location=device)
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    print(f"Loaded model from {model_path}")

    # Initialize data module
    data_module = BRATSDataModule(
        data_dir=data_root,
        batch_size=1,  # One patient per batch
        test_size=0.2,
        patch_size=(128, 128, 128),
        num_workers=4,
        use_adaptive_patch=True
    )
    
    # Get test data dictionaries
    test_data_dicts = data_module.get_data_dicts(test=True)
    if not test_data_dicts:
        print("No test patients found!")
        return
    
    # Limit to max patients
    test_data_dicts = test_data_dicts[:max_patients]
    
    # Create test dataloader
    test_loader = data_module.get_test_dataloader(test_data_dicts)
    
    # Process each patient
    for batch in test_loader:
        patient_id = batch["patient_id"][0]  # Batch size is 1
        print(f"Processing {patient_id}...")
        
        # Concatenate modalities: [B, C, D, H, W]
        modalities = data_module.modalities
        x = torch.cat([batch[mod] for mod in modalities], dim=1).to(device)
        
        # Get affine matrix from metadata
        affine = batch[f"{modalities[0]}_meta_dict"]["affine"][0].numpy()
        
        # Predict
        model.eval()
        with torch.no_grad():
            output = model(x)
            pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
            pred = np.where(pred == 3, 4, pred)  # Map label 3 (enhancing) -> 4
        
        # Save prediction as NIfTI
        save_prediction_as_nifti(pred, patient_id, output_dir, affine)
        
        # Visualize
        visualize_prediction(batch, pred, patient_id)

    print(f"Inference completed! Predictions saved to {output_dir}")

def save_prediction_as_nifti(pred, patient_id, output_dir, affine):
    """Save prediction as NIfTI file with original affine"""
    os.makedirs(output_dir, exist_ok=True)
    file_name = f"{patient_id}_pred.nii.gz"
    output_path = os.path.join(output_dir, file_name)
    
    # Create NIfTI image
    img = nib.Nifti1Image(pred.astype(np.uint8), affine)
    nib.save(img, output_path)
    print(f"Saved prediction to {output_path}")

def visualize_prediction(batch, pred, patient_id, slice_idx=None):
    """Visualize prediction overlay on FLAIR (using preprocessed data)"""
    flair = batch["flair"][0, 0].cpu().numpy()  # [D, H, W]
    
    # Default to middle axial slice
    if slice_idx is None:
        slice_idx = flair.shape[2] // 2
    
    # Extract slices
    flair_slice = flair[:, :, slice_idx]
    pred_slice = pred[:, :, slice_idx]
    
    # Plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(flair_slice.T, cmap="gray", origin="lower")
    plt.title(f"FLAIR - {patient_id}")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(flair_slice.T, cmap="gray", origin="lower")
    plt.imshow(pred_slice.T, cmap="jet", alpha=0.5, origin="lower", vmin=0, vmax=4)
    plt.title("Prediction Overlay")
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    data_root = "/home/hti/nandhish/BRATS-3D-UNet/data"
    model_path = "best_model.pth"
    output_dir = "predictions"
    
    run_test_inference(data_root, model_path, output_dir, max_patients=9)