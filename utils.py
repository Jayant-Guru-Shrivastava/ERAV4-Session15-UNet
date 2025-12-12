import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

def dice_loss(pred, target):
    smooth = 1e-5
    
    # flatten predictions and targets
    pred = pred.view(-1)
    target = target.view(-1)
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    
    return 1 - dice

class PetDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None, target_transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        self.images_dir = os.path.join(root_dir, 'images')
        self.masks_dir = os.path.join(root_dir, 'annotations', 'trimaps')
        
        self.image_filenames = []
        if os.path.exists(self.images_dir) and os.path.exists(self.masks_dir):
            all_images = [f for f in os.listdir(self.images_dir) if f.endswith('.jpg')]
            # Filter valid images that have corresponding masks
            self.image_filenames = [f for f in all_images if os.path.exists(os.path.join(self.masks_dir, os.path.splitext(f)[0] + '.png'))]
        
        # Simple split: 80% train, 20% val
        # Sorting ensures deterministic split
        self.image_filenames.sort()
        # Limit to 2000 images for speed
        self.image_filenames = self.image_filenames[:2000]
        
        split_idx = int(0.8 * len(self.image_filenames))
        if split == 'train':
            self.image_filenames = self.image_filenames[:split_idx]
        else:
            self.image_filenames = self.image_filenames[split_idx:]

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, os.path.splitext(img_name)[0] + '.png')
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        
        # Resize parameters
        size = (128, 128)
        image = image.resize(size, Image.BILINEAR)
        mask = mask.resize(size, Image.NEAREST)
        
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
            
        # Preprocess mask
        # Example mask values: 1: Foreground, 2: Background, 3: Not classified
        # We want binary: 1 for pet, 0 for everything else.
        mask_np = np.array(mask)
        mask_np = np.where(mask_np == 1, 1.0, 0.0) # Pet is 1
        mask_tensor = torch.from_numpy(mask_np).float().unsqueeze(0) # Add channel dim
        
        return image, mask_tensor

def get_loaders(data_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = PetDataset(data_dir, split='train', transform=transform)
    val_dataset = PetDataset(data_dir, split='val', transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader
