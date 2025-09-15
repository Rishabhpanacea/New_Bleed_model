import os
import nibabel as nib
import numpy as np
import torch.optim as optim
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.utils.losses import GeneralizedDiceLoss,  BCEDiceLoss
from torch.utils.data import Dataset, DataLoader
from src.utils.utils import custom_collate_BHSD
import torch.nn.functional as F
import torch
from src.configuration.config import (
    datadict, TrainingDir, batch_size, num_epochs, num_workers,
    pin_memory, LEARNING_RATE, IMAGE_HEIGHT, IMAGE_WIDTH,newDatadict
)

from torch.utils.data import Dataset, DataLoader
from src.Models.D_UNet import UNet3D
import os
import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F
from src.Models.D_UNet import UNet3D, ResidualUNetSE3D
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

datadict = {'BackGround' :0, 
            'Bleed-Subdural': 1,  
            'Scalp-Hematoma' :2, 
            'Bleed-Others':3, 
            'Bleed-Intraventricular':4,  
            'Bleed-Epidural': 5 , 
            'Bleed-Contusion': 6, 
            'Bleed-Hematoma' :7, 
            'Bleed-Subarachnoid': 8}

class CustomDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, datadict=datadict):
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
        masks = F.one_hot(masks.long(), num_classes=9)
        masks = masks.permute(3, 0, 1, 2)
        return images , masks.float()
    
    def __len__(self):
        return len(self.series)

    def __getitem__(self, index):
        Maskvolume = []
        ImageVolume = []
        # print(self.series[index])
        flag = 0
        for key in range(len(self.reversed_dict.keys())):
            catag = self.reversed_dict[key]
            Maskcatgvolume = []
            Masks = os.path.join(self.mask_dir, os.listdir(self.mask_dir)[index], catag)
            MasksList = os.listdir(Masks)
            MasksList = sorted(MasksList)
            
            for msk in MasksList:
                pngMask = Image.open(os.path.join(Masks, msk))
                pngMask = np.array(pngMask)
                Maskcatgvolume.append(pngMask)
    
                if msk in self.images and flag == 0:
                    pngimage = Image.open(os.path.join(self.image_dir ,msk))
                    pngimage = np.array(pngimage)
                    ImageVolume.append(pngimage)
            flag = 1
                    
            Maskcatgvolume = np.stack(Maskcatgvolume, axis = 0)
            Maskvolume.append(Maskcatgvolume)
            
        Maskvolume = np.stack(Maskvolume, axis = 0)
        ImageVolume = np.stack(ImageVolume, axis = 0)
        Maskvolume = np.argmax(Maskvolume, axis=0)
        
        if self.transform is not None:
            transformed_image_volume, transformed_mask_volume = self.transform_volume(ImageVolume.transpose(1,2 ,0), Maskvolume.transpose(1, 2 ,0))

        return transformed_image_volume.unsqueeze(0), transformed_mask_volume

        

        ImageVolume = torch.tensor(ImageVolume, dtype=torch.float16)
        Maskvolume = torch.tensor(Maskvolume, dtype=torch.float16)



        return ImageVolume, Maskvolume

import torch
from torch.utils.data._utils.collate import default_collate

def new_custom_collate_BHSD_v2(batch):
    # Determine the max depth in the batch
    max_depth = max(x.shape[1] for x, _ in batch)

    newImageVolume = []
    newMaskVolume = []

    for x, y in batch:
        current_depth = x.shape[1]
        rem_slices = max_depth - current_depth

        # Repeat entire volume until we are close to or over the max depth
        while x.shape[1] < max_depth:
            x = torch.cat((x, x), dim=1)
            y = torch.cat((y, y), dim=1)

        # Trim if we exceeded max_depth
        x = x[:, :max_depth, :, :]
        y = y[:, :max_depth, :, :]

        newImageVolume.append(x)
        newMaskVolume.append(y)

    newImageVolume = torch.stack(newImageVolume, dim=0)
    newMaskVolume = torch.stack(newMaskVolume, dim=0)

    return newImageVolume, newMaskVolume


def main():

    IMAGE_HEIGHT = 64
    IMAGE_WIDTH = 64
    train_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    TrainingDir = '/home/omen/Documents/Rishabh/TrainingDataApp/TrainingData'
    ImagesDir = os.path.join(TrainingDir, 'Images')
    MasksDir = os.path.join(TrainingDir, 'Masks')
    dataset = CustomDataset(ImagesDir, MasksDir, train_transform)


    train_loader = DataLoader(
            dataset,
            batch_size=4,
            num_workers=4,
            pin_memory=False,
            shuffle=True,
            collate_fn=new_custom_collate_BHSD_v2,
        )




    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResidualUNetSE3D(in_channels=1, out_channels=9).to(device)
    # model = UNet3D(in_channels=1, out_channels=9).to(device)
    # checkpoint = torch.load('model_checkpoint.pth')  # or 'model_checkpoint.pth.tar' 
    # model.load_state_dict(checkpoint)

    # criterion = nn.BCEWithLogitsLoss()
    criterion = BCEDiceLoss()
    weights = torch.tensor([0.2, 0.8, 1.0, 1.0, 1.0, 0.5, 0.7 , 0.5, 0.5]).to(device)
    criterion.dice.weight = weights  # Set weight buffer manually


    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            # Backpropagation with scaled gradients
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item()}")

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss}")

        scheduler.step(avg_loss)  # 🔁 Update LR based on loss
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']}")
        
        # Save model checkpoint
        checkpoint_path = f"model_checkpoint.pth"
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    print("Training complete!")

if __name__ == "__main__":
    main()