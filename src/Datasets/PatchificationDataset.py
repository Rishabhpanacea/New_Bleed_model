import os
import json
import numpy as np
from torch.utils.data import Dataset
import nibabel as nib

class PatchificationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, Patches_json_path):
        self.images_dir = images_dir
        self.mask_dir = masks_dir
        self.Files = os.listdir(self.images_dir)
        with open(Patches_json_path, "r") as f:
            self.Patches = json.load(f)
    
    def __len__(self):
        return len(self.Patches)
    
    def pad_to_128_z(self, volume):
        pad_total = 128 - volume.shape[0]
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        return np.pad(volume, ((pad_before, pad_after), (0,0), (0,0)), mode='constant')


    def __getitem__(self, index):
        Filename = self.Patches[index]['Filename']
        Index = self.Patches[index]['Index']
        z = Index[0]
        y = Index[1]
        x = Index[2]
        image_path = os.path.join(self.images_dir, Filename)
        mask_path = os.path.join(self.mask_dir, Filename)
        img = nib.load(image_path)
        msk = nib.load(mask_path)
        img_data = img.get_fdata()
        msk_data = msk.get_fdata()
        img_data = np.clip(img_data, -1024, 3071)
    
        img_data = np.transpose(img_data, (2,1,0))
        msk_data = np.transpose(msk_data, (2,1,0))

        # padding_data = np.zeros((128 - img_data.shape[0], img_data.shape[1], img_data.shape[2])) 
        # img_data = np.concatenate((img_data, padding_data), axis=0)
        # msk_data = np.concatenate((msk_data, padding_data), axis=0)
        img_data = self.pad_to_128_z(img_data)
        msk_data = self.pad_to_128_z(msk_data)


        PatchImage = img_data[z[0]:z[1], y[0]:y[1] ,x[0]:x[1]]
        PatchMask = msk_data[z[0]:z[1], y[0]:y[1] ,x[0]:x[1]]

        return PatchImage, PatchMask
    






class PatchificationDatasetv2(Dataset):
    def __init__(self, images_dir, masks_dir, Patches_json_path, z_slices):
        self.images_dir = images_dir
        self.mask_dir = masks_dir
        self.Files = os.listdir(self.images_dir)
        self.z_slices = z_slices
        with open(Patches_json_path, "r") as f:
            self.Patches = json.load(f)
    
    def __len__(self):
        return len(self.Patches)
    


    def __getitem__(self, index):
        Filename = self.Patches[index]['Filename']
        Index = self.Patches[index]['Index']
        z = Index[0]
        y = Index[1]
        x = Index[2]
        image_path = os.path.join(self.images_dir, Filename)
        mask_path = os.path.join(self.mask_dir, Filename)
        img = nib.load(image_path)
        msk = nib.load(mask_path)
        img_data = img.get_fdata()
        msk_data = msk.get_fdata()
        img_data = np.clip(img_data, -1024, 3071)




        img_data = np.transpose(img_data, (2,1,0))
        msk_data = np.transpose(msk_data, (2,1,0))

        remaining_slices = self.z_slices - img_data.shape[0]
        front_remaining_slices = remaining_slices//2
        back_remaining_slices = remaining_slices//2 + remaining_slices%2

        front_padding_data = np.zeros((front_remaining_slices, img_data.shape[1], img_data.shape[2])) 
        back_padding_data = np.zeros((back_remaining_slices, img_data.shape[1], img_data.shape[2])) 
        
        img_data = np.concatenate((front_padding_data, img_data), axis=0)
        msk_data = np.concatenate((front_padding_data, msk_data), axis=0)
        img_data = np.concatenate((img_data, back_padding_data), axis=0)
        msk_data = np.concatenate((msk_data, back_padding_data), axis=0)


        PatchImage = img_data[z[0]:z[1], y[0]:y[1] ,x[0]:x[1]]
        PatchMask = msk_data[z[0]:z[1], y[0]:y[1] ,x[0]:x[1]]

        return PatchImage, PatchMask