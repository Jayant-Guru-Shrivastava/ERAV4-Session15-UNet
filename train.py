import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import csv
import time
from model import UNet
from utils import get_loaders, dice_loss

def train_one_epoch(model, loader, optimizer, criterion, device, loss_name):
    model.train()
    running_loss = 0.0
    
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        if loss_name == 'bce':
            # BCEWithLogitsLoss takes raw logits
            loss = criterion(outputs, masks)
        elif loss_name == 'dice':
            # Dice loss expects probabilities [0,1], so apply sigmoid
            loss = criterion(torch.sigmoid(outputs), masks)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
    return running_loss / len(loader.dataset)

def validate(model, loader, criterion, device, loss_name):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            
            if loss_name == 'bce':
                loss = criterion(outputs, masks)
            elif loss_name == 'dice':
                loss = criterion(probs, masks)
            
            running_loss += loss.item() * images.size(0)
            
            # Calculate Dice Score (1 - DiceLoss) for metric
            # If using dice loss, criterion is dice_loss
            d_loss = dice_loss(probs, masks)
            running_dice += (1 - d_loss).item() * images.size(0)
            
    epoch_loss = running_loss / len(loader.dataset)
    epoch_dice = running_dice / len(loader.dataset)
    return epoch_loss, epoch_dice

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--downsample', type=str, required=True, choices=['maxpool', 'strided_conv'])
    parser.add_argument('--upsample', type=str, required=True, choices=['transpose', 'upsampling'])
    parser.add_argument('--loss', type=str, required=True, choices=['bce', 'dice'])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    
    # Create experiment name
    exp_name = f"DS-{args.downsample}_US-{args.upsample}_Loss-{args.loss}"
    print(f"Starting experiment: {exp_name}")
    
    # Device config
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data loaders
    train_loader, val_loader = get_loaders('data', batch_size=args.batch_size)
    
    # Model
    # n_channels=3 (RGB), n_classes=1 (Binary)
    model = UNet(n_channels=3, n_classes=1, downsample_mode=args.downsample, upsample_mode=args.upsample)
    model = model.to(device)
    
    # Loss and Optimizer
    if args.loss == 'bce':
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = dice_loss
        
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Logs
    if not os.path.exists('results'):
        os.makedirs('results')
    
    log_file = os.path.join('results', f'{exp_name}.csv')
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_dice', 'time'])
    
    best_val_dice = 0.0
    
    start_time = time.time()
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, args.loss)
        val_loss, val_dice = validate(model, val_loader, criterion, device, args.loss)
        
        epoch_time = time.time() - epoch_start
        
        print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Dice: {val_dice:.4f} - Time: {epoch_time:.2f}s")
        
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, train_loss, val_loss, val_dice, epoch_time])
            
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), os.path.join('results', f'{exp_name}_best.pth'))
            
    total_time = time.time() - start_time
    print(f"Experiment {exp_name} finished in {total_time/60:.2f} mins. Best Val Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    main()
