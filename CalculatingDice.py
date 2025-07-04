import torch
from src.Models.D_UNet import UNet3D, ResidualUNetSE3D
import os
import nibabel as nib
import numpy as np
import torch.optim as optim
import albumentations as A
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from src.utils.losses import GeneralizedDiceLoss, DiceLoss, BCEDiceLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model and loss function
model = ResidualUNetSE3D(in_channels=1, out_channels=6).to(device)
checkpoint = torch.load('model_checkpoint.pth')  # or 'model_checkpoint.pth.tar'
model.load_state_dict(checkpoint)



newDatadict = {
    'BackGround': 0,
    'Bleed-Subdural': 1,
    'Scalp-Hematoma': 2,
    'Bleed-Others': 3,
    'Bleed-Intraventricular': 4,
    'Bleed-Epidural': 5,}
class BHSD_3D(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, datadict=newDatadict):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)
        self.series = os.listdir(mask_dir)
        self.datadict = datadict
        reversed_dict = {v: k for k, v in datadict.items()}
        self.reversed_dict = reversed_dict

    def transform_volume(self, image_volume, mask_volume):
        transformed = self.transform(
                image=image_volume, 
                mask=mask_volume
            )
        images = transformed['image']
        masks = transformed['mask'].permute(2, 0, 1)
        masks = F.one_hot(masks.long(), num_classes=6)
        masks = masks.permute(3, 0, 1, 2)
        return images , masks.float()

    

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        nii_segementation = nib.load(os.path.join(self.mask_dir, self.images[index]))
        nii_image = nib.load(os.path.join(self.image_dir, self.images[index]))
        
        # Get the image data as a NumPy array
        image_data = nii_image.get_fdata()
        segementation_data = nii_segementation.get_fdata()

        if self.transform is not None:
            transformed_image_volume, transformed_mask_volume = self.transform_volume(image_data, segementation_data)

        transformed_image_volume = transformed_image_volume.unsqueeze(0)
        # transformed_mask_volume = transformed_mask_volume.unsqueeze(0)
        return transformed_image_volume, transformed_mask_volume




Dir = r"C:\Users\Rishabh\Downloads\label_192\label_192"
masks_path = os.path.join(Dir, 'ground truths')
images_path = os.path.join(Dir, 'images')
masks = os.listdir(masks_path)
images = os.listdir(images_path)
# os.listdir(Dir)

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
train_transform = A.Compose(
    [
        # A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ],
)

data = BHSD_3D(images_path, masks_path, train_transform)
train_loader = DataLoader(
        data,
        batch_size=1,
        num_workers=2,
        pin_memory=True,
        shuffle=True,
)


import torch

def dice_score_binary(preds: torch.Tensor, targets: torch.Tensor, smooth=1e-6):
    """
    Computes Dice Score for binary segmentation.

    Args:
        preds (torch.Tensor): Predictions (N, 1, H, W, [D]) — logits or probs.
        targets (torch.Tensor): Ground truth binary masks (N, 1, H, W, [D]).
        smooth (float): Smoothing term to avoid division by zero.

    Returns:
        float: Dice score.
    """
    preds = torch.sigmoid(preds) if preds.max() > 1 else preds  # Convert logits to probs if needed
    preds = (preds > 0.5).float()  # Binarize predictions

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()

    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.item()




Total_dice = 0 
for batch_idx, (inputs, targets) in enumerate(train_loader):
    print(inputs.shape)
    print(targets.shape)
    inputs = inputs.to(device)
    targets = targets.to(device)
    pred = model(inputs)
    dicescore = dice_score_binary(pred, targets)
    print(dicescore)
    Total_dice = Total_dice + dicescore

    del inputs, targets, pred  

    # Free up memory
    torch.cuda.empty_cache()





print('Total Dice score :- ', Total_dice/len(train_loader))