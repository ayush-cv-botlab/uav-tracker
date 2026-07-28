import os
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# ==========================================
# 1. THE DATASET (Outputs 127, 255, and 32x32 Grids)
# ==========================================
class SiameseTrackingDataset(Dataset):
    def __init__(self, sequence_root, template_size=127, search_size=255, output_grid=32):
        self.sequence_root = sequence_root
        self.template_size = template_size
        self.search_size = search_size
        self.output_grid = output_grid
        
        # NOTE: Ensure sequence_root points to a folder containing your video sequence folders
        self.sequences = [os.path.join(sequence_root, d) for d in os.listdir(sequence_root) 
                          if os.path.isdir(os.path.join(sequence_root, d))]
        
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.sequences) * 100 

    def _parse_yolo_label(self, label_path, img_w, img_h):
        if not os.path.exists(label_path):
            return None
        with open(label_path, 'r') as f:
            lines = f.readlines()
            if not lines:
                return None
            _, xc, yc, w, h = map(float, lines[0].strip().split())
            abs_x = int((xc - w / 2) * img_w)
            abs_y = int((yc - h / 2) * img_h)
            abs_w = int(w * img_w)
            abs_h = int(h * img_h)
            return [abs_x, abs_y, abs_w, abs_h]

    def _crop_and_pad(self, image, bbox, output_sz):
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        context_margin = 0.5 * (w + h)
        sz = np.sqrt((w + context_margin) * (h + context_margin))
        x1, y1 = int(cx - sz / 2), int(cy - sz / 2)
        x2, y2 = int(x1 + sz), int(y1 + sz)
        
        img_h, img_w, _ = image.shape
        pad_x1, pad_y1 = max(0, -x1), max(0, -y1)
        pad_x2, pad_y2 = max(0, x2 - img_w), max(0, y2 - img_h)
        
        activated_crop = image[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
        if pad_x1 > 0 or pad_y1 > 0 or pad_x2 > 0 or pad_y2 > 0:
            activated_crop = cv2.copyMakeBorder(activated_crop, pad_y1, pad_y2, pad_x1, pad_x2, cv2.BORDER_CONSTANT, value=0)
            
        return cv2.resize(activated_crop, (output_sz, output_sz)), (x1, y1, sz)

    def _generate_targets(self, search_bbox, crop_meta):
        crop_x1, crop_y1, crop_sz = crop_meta
        sx, sy, sw, sh = search_bbox
        rx = (sx - crop_x1) * (self.search_size / crop_sz)
        ry = (sy - crop_y1) * (self.search_size / crop_sz)
        rw = sw * (self.search_size / crop_sz)
        rh = sh * (self.search_size / crop_sz)
        
        stride = self.search_size / self.output_grid
        target_cx, target_cy = (rx + rw / 2) / stride, (ry + rh / 2) / stride
        
        cls_map = np.zeros((1, self.output_grid, self.output_grid), dtype=np.float32)
        grid_x, grid_y = np.meshgrid(np.arange(self.output_grid), np.arange(self.output_grid))
        
        sigma = 1.0
        dist_sq = (grid_x - target_cx)**2 + (grid_y - target_cy)**2
        cls_map[0] = np.exp(-dist_sq / (2 * sigma**2))
        
        reg_map = np.zeros((4, self.output_grid, self.output_grid), dtype=np.float32)
        for g_y in range(self.output_grid):
            for g_x in range(self.output_grid):
                pixel_x = g_x * stride + stride / 2
                pixel_y = g_y * stride + stride / 2
                reg_map[0, g_y, g_x] = pixel_x - rx
                reg_map[1, g_y, g_x] = pixel_y - ry
                reg_map[2, g_y, g_x] = (rx + rw) - pixel_x
                reg_map[3, g_y, g_x] = (ry + rh) - pixel_y
                
        return torch.tensor(cls_map), torch.tensor(reg_map)

    def __getitem__(self, idx):
        try:
            seq_path = random.choice(self.sequences)
            
            img_dir = os.path.join(seq_path, 'images')
            lbl_dir = os.path.join(seq_path, 'labels')
            
            all_frames = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
            
            idx_z = random.randint(0, len(all_frames) - 15)
            idx_x = idx_z + random.randint(1, 12) 
            
            # 1. Load Template (Time T)
            img_z_path = os.path.join(img_dir, all_frames[idx_z])
            lbl_z_path = os.path.join(lbl_dir, all_frames[idx_z].replace('.jpg', '.txt').replace('.png', '.txt'))
            
            img_z = cv2.imread(img_z_path)
            bbox_z = self._parse_yolo_label(lbl_z_path, img_z.shape[1], img_z.shape[0])
                
            # 2. Load Search Image (Time T + offset)
            img_x_path = os.path.join(img_dir, all_frames[idx_x])
            lbl_x_path = os.path.join(lbl_dir, all_frames[idx_x].replace('.jpg', '.txt').replace('.png', '.txt'))
            
            img_x = cv2.imread(img_x_path)
            bbox_x = self._parse_yolo_label(lbl_x_path, img_x.shape[1], img_x.shape[0])
                
            if bbox_z is None or bbox_x is None:
                return self.__getitem__(random.randint(0, self.__len__() - 1))
                
            # 3. Generate Siamese crops
            crop_z, _ = self._crop_and_pad(img_z, bbox_z, self.template_size)
            
            # --- THE FIX IS HERE ---
            # Crop the search area based on the PREVIOUS frame's position (bbox_z)
            # This forces the drone to be off-center, simulating real movement!
            crop_x, crop_meta = self._crop_and_pad(img_x, bbox_z, self.search_size)
            
            # Generate targets based on where the new box (bbox_x) is relative to the old crop position
            gt_cls, gt_reg = self._generate_targets(bbox_x, crop_meta)
            
            return self.to_tensor(crop_z), self.to_tensor(crop_x), gt_cls, gt_reg
        except Exception as e:
            return self.__getitem__(random.randint(0, self.__len__() - 1))
        
# ==========================================
# 2. THE MODEL (RepVGG + Neck + Head)
# ==========================================
class RepVGGTrainingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.rbr_dense = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.rbr_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        if out_channels == in_channels and stride == 1:
            self.rbr_identity = nn.BatchNorm2d(in_channels)
        else:
            self.rbr_identity = None
            
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        id_out = 0 if self.rbr_identity is None else self.rbr_identity(x)
        out = self.rbr_dense(x) + self.rbr_1x1(x) + id_out
        return self.relu(out)

class RepVGGBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # Total stride = 8
        self.stage1 = RepVGGTrainingBlock(3, 64, stride=2)
        self.stage2 = RepVGGTrainingBlock(64, 128, stride=2)
        self.stage3 = RepVGGTrainingBlock(128, 256, stride=2)
        
    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x

class DepthwiseXCorr(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, z, x):
        B, C, Hz, Wz = z.size()
        _, _, Hx, Wx = x.size()
        x_reshaped = x.view(1, B * C, Hx, Wx)
        z_reshaped = z.view(B * C, 1, Hz, Wz)
        
        pad_h, pad_w = Hz // 2, Wz // 2
        x_padded = F.pad(x_reshaped, (pad_w, pad_w, pad_h, pad_h))
        out = F.conv2d(x_padded, z_reshaped, groups=B * C)
        out = out.view(B, C, out.size(2), out.size(3))
        # Force exact match to 32x32 target grid
        out = F.interpolate(out, size=(32, 32), mode='bilinear', align_corners=False)
        return out

class TrackingHead(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        self.cls_branch = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )
        self.reg_branch = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 4, kernel_size=1)
        )

    def forward(self, correlation_map):
        return self.cls_branch(correlation_map), self.reg_branch(correlation_map)

class SiameseRepVGGTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = RepVGGBackbone()
        self.neck = DepthwiseXCorr()
        self.head = TrackingHead(in_channels=256)

    def forward(self, template, search):
        z_feat = self.backbone(template)
        x_feat = self.backbone(search)
        corr_map = self.neck(z_feat, x_feat)
        return self.head(corr_map)


# ==========================================
# 3. MASKED LOSS FUNCTION
# ==========================================
# def tracker_loss(pred_cls, pred_reg, gt_cls, gt_reg):
#     # 1. Classification Loss (Is the drone there?)
#     # Using BCEWithLogits so we don't need a Sigmoid layer in the model
#     loss_cls = F.binary_cross_entropy_with_logits(pred_cls, gt_cls)
    
#     # 2. Regression Loss (How big is the box?)
#     # We only care about bounding box accuracy where the drone ACTUALLY is.
#     # Create a mask where the ground truth heatmap is strong (> 0.5)
#     mask = (gt_cls > 0.5).float()
    
#     # Calculate Smooth L1 Loss but zero out the background pixels
#     loss_reg = F.smooth_l1_loss(pred_reg * mask, gt_reg * mask, reduction='sum')
    
#     # Average the regression loss only over the valid target pixels
#     num_valid_pixels = mask.sum() + 1e-5 
#     loss_reg = loss_reg / num_valid_pixels
    
#     # Combine losses (Regression is often weighted slightly higher)
#     total_loss = loss_cls + (1.2 * loss_reg)
#     return total_loss, loss_cls, loss_reg

def tracker_loss(pred_cls, pred_reg, gt_cls, gt_reg, alpha=0.25, gamma=2.0):
    # ====================================================
    # 1. CLASSIFICATION LOSS (Focal Loss)
    # ====================================================
    # Get standard BCE loss, but do NOT average it yet (reduction='none')
    # This gives us a 32x32 map of individual pixel errors.
    bce_loss = F.binary_cross_entropy_with_logits(pred_cls, gt_cls, reduction='none')
    
    # Convert raw logits to probabilities (0.0 to 1.0)
    prob = torch.sigmoid(pred_cls)
    
    # Calculate p_t (The network's predicted probability for the TRUE class)
    # If gt=1, p_t = prob. If gt=0, p_t = (1 - prob).
    p_t = prob * gt_cls + (1 - prob) * (1 - gt_cls)
    
    # Calculate the focal modulating factor: (1 - p_t)^gamma
    # If the network is highly confident AND correct (p_t is near 1.0), this factor drops to 0.
    modulating_factor = (1.0 - p_t) ** gamma
    
    # Calculate alpha weight to balance the massive amount of background pixels
    alpha_weight = alpha * gt_cls + (1.0 - alpha) * (1 - gt_cls)
    
    # Multiply BCE by the focal weights and take the final average
    loss_cls = (alpha_weight * modulating_factor * bce_loss).mean()
    
    
    # ====================================================
    # 2. REGRESSION LOSS (Smooth L1)
    # ====================================================
    # We only care about bounding box accuracy where the drone ACTUALLY is.
    mask = (gt_cls > 0.5).float()
    
    # Calculate Smooth L1 Loss but zero out the background pixels
    loss_reg = F.smooth_l1_loss(pred_reg * mask, gt_reg * mask, reduction='sum')
    
    # Average the regression loss only over the valid target pixels
    num_valid_pixels = mask.sum() + 1e-5 
    loss_reg = loss_reg / num_valid_pixels
    
    # Combine losses
    total_loss = loss_cls + (1.2 * loss_reg)
    
    return total_loss, loss_cls, loss_reg
# ==========================================
# 4. THE TRAINING LOOP
# ==========================================
def main():
    # 1. Settings
    DATASET_DIR = "/home/ayushkumar/aot-dataset2/tracker dataset" # <--- UPDATE THIS TO YOUR FOLDER
    BATCH_SIZE = 4
    EPOCHS = 100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    
    # 2. Initialize Data
    train_dataset = SiameseTrackingDataset(sequence_root=DATASET_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, drop_last=True)
    
    # 3. Initialize Model & Optimizer
    model = SiameseRepVGGTracker().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    # 4. Train
    print("Starting Training...")
    model.train()
    
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        
        for batch_idx, (template, search, gt_cls, gt_reg) in enumerate(train_loader):
            template = template.to(device)
            search = search.to(device)
            gt_cls = gt_cls.to(device)
            gt_reg = gt_reg.to(device)
            
            # Forward
            optimizer.zero_grad()
            pred_cls, pred_reg = model(template, search)
            
            # Loss
            loss, l_cls, l_reg = tracker_loss(pred_cls, pred_reg, gt_cls, gt_reg)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] "
                      f"Total Loss: {loss.item():.4f} (Cls: {l_cls.item():.4f}, Reg: {l_reg.item():.4f})")
                
        print(f"--- Epoch {epoch+1} Complete. Avg Loss: {epoch_loss/len(train_loader):.4f} ---")
        if ((epoch+1)%10==0):
            save_path = f"repvgg_tracker_{epoch}.pth"
            torch.save(model.state_dict(), save_path)
        
    # 5. Save the final weights
    save_path = "repvgg_tracker_final.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete! Weights saved to {save_path}")

if __name__ == "__main__":
    main()