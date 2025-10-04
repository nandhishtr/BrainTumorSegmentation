import os
import glob
import numpy as np
import torch
from sklearn.model_selection import train_test_split

# MONAI imports
from monai.data import Dataset, DataLoader, CacheDataset
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld,
    RandFlipd, RandRotate90d, RandScaleIntensityd, RandShiftIntensityd,
    EnsureTyped, NormalizeIntensityd, ToTensord, ScaleIntensityRangePercentilesd,
    SpatialPadd, Resized, RandSpatialCropd
)

class BRATSDataModule:
    def __init__(self, data_dir, batch_size=2, test_size=0.2, cache_rate=0.1, 
                 patch_size=(128, 128, 128), num_workers=4, use_adaptive_patch=False):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.test_size = test_size
        self.cache_rate = cache_rate
        self.patch_size = patch_size
        self.num_workers = num_workers
        self.use_adaptive_patch = use_adaptive_patch
        
        # BRATS modalities
        self.modalities = ['flair', 't1', 't1ce', 't2']
        
    def get_data_dicts(self, test = False):
        """Create data dictionaries for MONAI Dataset"""
        data_dicts = []
        
        # Search for patient directories in both BraTS2019 and BraTS2020
        if test:
            data_directory = ['test']
        else:
            data_directory = ['BraTS2019', 'BraTS2020']
        for year in data_directory:
            year_path = os.path.join(self.data_dir, year)
            if not os.path.exists(year_path):
                continue
                
            # Find all patient directories
            patient_dirs = glob.glob(os.path.join(year_path, '*'))
            patient_dirs = [d for d in patient_dirs if os.path.isdir(d)]
            
            for patient_dir in patient_dirs:
                patient_id = os.path.basename(patient_dir)
                
                # Create data dictionary for this patient
                data_dict = {
                    'patient_id': patient_id,
                    'seg': os.path.join(patient_dir, f'{patient_id}_seg.nii.gz')
                }
                
                # Add modality paths
                for modality in self.modalities:
                    # Try both .nii and .nii.gz extensions
                    nii_path = os.path.join(patient_dir, f'{patient_id}_{modality}.nii')
                    nii_gz_path = os.path.join(patient_dir, f'{patient_id}_{modality}.nii.gz')
                    
                    if os.path.exists(nii_gz_path):
                        data_dict[modality] = nii_gz_path
                    elif os.path.exists(nii_path):
                        data_dict[modality] = nii_path
                    else:
                        print(f"Warning: Missing {modality} for patient {patient_id}")
                        continue
                
                # Only add if all modalities and segmentation exist
                if len(data_dict) == len(self.modalities) + 2:  # +2 for patient_id and seg
                    # Check if segmentation file exists
                    seg_nii = os.path.join(patient_dir, f'{patient_id}_seg.nii')
                    if os.path.exists(seg_nii):
                        data_dict['seg'] = seg_nii
                    
                    if os.path.exists(data_dict['seg']):
                        data_dicts.append(data_dict)
            
            print(f"Found {len([d for d in data_dicts if year in d['seg']])} patients in {year}")
        
        print(f"Total patients found: {len(data_dicts)}")
        return data_dicts
    
    def get_train_transforms(self):
        """Training transforms with augmentation"""
        transforms = [
            LoadImaged(keys=self.modalities + ['seg'], image_only=True),
            EnsureChannelFirstd(keys=self.modalities + ['seg']),
            Orientationd(keys=self.modalities + ['seg'], axcodes="RAS"),
            
            # Clip intensity outliers using percentiles
            ScaleIntensityRangePercentilesd(
                keys=self.modalities,
                lower=1, upper=99,  # Use 1st and 99th percentiles
                b_min=0.0, b_max=1.0,
                clip=True
            ),
            
            # Normalize each modality to zero mean, unit variance
            NormalizeIntensityd(keys=self.modalities, nonzero=True, channel_wise=True),
            
            # Crop foreground
            CropForegroundd(keys=self.modalities + ['seg'], source_key=self.modalities[0]),
        ]
        
        # Add padding to ensure minimum size for patch cropping
        min_size = [max(self.patch_size[i], 64) for i in range(3)]  # Ensure at least 64 in each dimension
        transforms.append(
            SpatialPadd(keys=self.modalities + ['seg'], spatial_size=min_size, method='end')
        )
        
        if self.use_adaptive_patch:
            # Use adaptive cropping that works with smaller images
            transforms.append(
                RandSpatialCropd(
                    keys=self.modalities + ['seg'],
                    roi_size=self.patch_size,
                    random_center=True,
                    random_size=False
                )
            )
        else:
            # Use the original patch sampling approach
            transforms.append(
                RandCropByPosNegLabeld(
                    keys=self.modalities + ['seg'],
                    label_key='seg',
                    spatial_size=self.patch_size,
                    pos=2, neg=1,  # 2:1 ratio of positive to negative samples
                    num_samples=4,  # Number of patches per image
                    image_key=self.modalities[0],
                    image_threshold=0,
                    allow_smaller=True  # Allow smaller crops if image is smaller
                )
            )
        
        # Add data augmentation
        transforms.extend([
            RandFlipd(keys=self.modalities + ['seg'], prob=0.5, spatial_axis=[0, 1, 2]),
            RandRotate90d(keys=self.modalities + ['seg'], prob=0.5, max_k=3, spatial_axes=[0, 1]),
            RandScaleIntensityd(keys=self.modalities, factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=self.modalities, offsets=0.1, prob=0.5),
            
            # Convert to tensors
            EnsureTyped(keys=self.modalities + ['seg']),
        ])
        
        return Compose(transforms)
    
    def get_val_transforms(self):
        """Validation transforms without augmentation"""
        transforms = [
            LoadImaged(keys=self.modalities + ['seg'], image_only=True),
            EnsureChannelFirstd(keys=self.modalities + ['seg']),
            Orientationd(keys=self.modalities + ['seg'], axcodes="RAS"),
            
            # Clip intensity outliers using percentiles
            ScaleIntensityRangePercentilesd(
                keys=self.modalities,
                lower=1, upper=99,
                b_min=0.0, b_max=1.0,
                clip=True
            ),
            
            NormalizeIntensityd(keys=self.modalities, nonzero=True, channel_wise=True),
            
            # Crop foreground
            CropForegroundd(keys=self.modalities + ['seg'], source_key=self.modalities[0]),
        ]
        
        # Add padding to ensure minimum size
        min_size = [max(self.patch_size[i], 64) for i in range(3)]
        transforms.append(
            SpatialPadd(keys=self.modalities + ['seg'], spatial_size=min_size, method='end')
        )
        
        if self.use_adaptive_patch:
            # Use center cropping for validation
            transforms.append(
                RandSpatialCropd(
                    keys=self.modalities + ['seg'],
                    roi_size=self.patch_size,
                    random_center=False,  # Center crop for validation
                    random_size=False
                )
            )
        else:
            transforms.append(
                RandCropByPosNegLabeld(
                    keys=self.modalities + ['seg'],
                    label_key='seg',
                    spatial_size=self.patch_size,
                    pos=1, neg=1,
                    num_samples=2,  # Fewer patches for validation
                    image_key=self.modalities[0],
                    image_threshold=0,
                    allow_smaller=True
                )
            )
        
        transforms.append(EnsureTyped(keys=self.modalities + ['seg']))
        
        return Compose(transforms)
    
    def get_test_transforms(self):
        """Test transforms for inference"""
        return Compose([
            LoadImaged(keys=self.modalities),
            EnsureChannelFirstd(keys=self.modalities),
            Orientationd(keys=self.modalities, axcodes="RAS"),
            ScaleIntensityRangePercentilesd(
                keys=self.modalities,
                lower=1, upper=99,
                b_min=0.0, b_max=1.0,
                clip=True
            ),
            NormalizeIntensityd(keys=self.modalities, nonzero=True, channel_wise=True),
            CropForegroundd(keys=self.modalities, source_key=self.modalities[0]),
            # Pad to minimum size for inference
            SpatialPadd(keys=self.modalities, spatial_size=self.patch_size, method='end'),
            EnsureTyped(keys=self.modalities),
        ])
    
    def get_dataloaders(self):
        """Create train and validation dataloaders"""
        # Get data dictionaries
        data_dicts = self.get_data_dicts()
        
        # Split data
        train_dicts, val_dicts = train_test_split(
            data_dicts, test_size=self.test_size, random_state=42
        )
        
        print(f"Training samples: {len(train_dicts)}")
        print(f"Validation samples: {len(val_dicts)}")
        
        # Create datasets
        train_ds = CacheDataset(
            data=train_dicts,
            transform=self.get_train_transforms(),
            cache_rate=self.cache_rate,
            num_workers=self.num_workers
        )
        
        val_ds = CacheDataset(
            data=val_dicts,
            transform=self.get_val_transforms(),
            cache_rate=self.cache_rate,
            num_workers=self.num_workers
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def get_test_dataloader(self, test_data_dicts):
        """Create test dataloader"""
        test_ds = Dataset(
            data=test_data_dicts,
            transform=self.get_test_transforms()
        )
        
        return DataLoader(
            test_ds,
            batch_size=1,  # Process one at a time for inference
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

def postprocess_label(label):
    """Convert BRATS labels to standard format"""
    # BRATS labels: 0=background, 1=necrotic, 2=edema, 4=enhancing
    # Convert to: 0=background, 1=necrotic, 2=edema, 3=enhancing
    label = torch.where(label == 4, 3, label)
    return label

def test_dataloader():
    """Test the dataloader implementation"""
    import matplotlib.pyplot as plt
    
    # Initialize data module
    data_module = BRATSDataModule(
        data_dir="/home/hti/nandhish/BRATS-3D-UNet/data",
        batch_size=1,
        patch_size=(96, 96, 96),  # Smaller patch size for testing
        cache_rate=0.0,  # No caching for testing
        use_adaptive_patch=True
    )
    
    # Get dataloaders
    train_loader, val_loader = data_module.get_dataloaders()
    
    # Test a batch
    for batch_data in train_loader:
        print("Batch keys:", batch_data.keys())
        
        # Get image and label
        image = torch.cat([
            batch_data['flair'], 
            batch_data['t1'], 
            batch_data['t1ce'], 
            batch_data['t2']
        ], dim=1)  # Concatenate modalities along channel dimension
        
        label = batch_data['seg']
        label = postprocess_label(label)
        
        print(f"Image shape: {image.shape}")  # Should be (B, 4, H, W, D)
        print(f"Label shape: {label.shape}")  # Should be (B, 1, H, W, D)
        print(f"Image dtype: {image.dtype}")
        print(f"Label dtype: {label.dtype}")
        print(f"Label unique values: {torch.unique(label)}")
        
        # Visualize middle slice
        mid_slice = image.shape[-1] // 2
        
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        
        modality_names = ['FLAIR', 'T1', 'T1CE', 'T2']
        for i in range(4):
            axes[i].imshow(image[0, i, :, :, mid_slice].cpu().numpy(), cmap='gray')
            axes[i].set_title(f'{modality_names[i]}')
            axes[i].axis('off')
        
        axes[4].imshow(label[0, 0, :, :, mid_slice].cpu().numpy(), cmap='nipy_spectral')
        axes[4].set_title('Segmentation')
        axes[4].axis('off')
        
        plt.tight_layout()
        plt.show()
        break

if __name__ == "__main__":
    test_dataloader()