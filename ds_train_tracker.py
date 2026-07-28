import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class SiameseTrackingDataset(Dataset):
    def __init__(self, sequence_root, template_size=127, search_size=255, output_grid=32):
        """
        Args:
            sequence_root (str): Path to directory containing vid folders 
                                 (e.g., vid1, vid2), each with 'images' and 'labels' subfolders.
        """
        self.sequence_root = sequence_root
        self.template_size = template_size
        self.search_size = search_size
        self.output_grid = output_grid
        
        # Discover all valid tracking video sequences
        self.sequences = [os.path.join(sequence_root, d) for d in os.listdir(sequence_root) 
                          if os.path.isdir(os.path.join(sequence_root, d))]
        
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        # Define an arbitrary epoch size based on sequence count * 100 iterations
        return len(self.sequences) * 100 

    def _parse_yolo_label(self, label_path, img_w, img_h):
        """Parses standard YOLO txt files into absolute pixel bounding boxes."""
        if not os.path.exists(label_path):
            return None
        with open(label_path, 'r') as f:
            lines = f.readlines()
            if not lines:
                return None
            # Assumes 1 target per frame for tracking
            _, xc, yc, w, h = map(float, lines[0].strip().split())
            
            # Convert normalized coordinates to absolute pixels
            abs_x = int((xc - w / 2) * img_w)
            abs_y = int((yc - h / 2) * img_h)
            abs_w = int(w * img_w)
            abs_h = int(h * img_h)
            return [abs_x, abs_y, abs_w, abs_h]

    def _crop_and_pad(self, image, bbox, output_sz):
        """Crops out a bounding box with context margin and pads if out-of-bounds."""
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        
        # Calculate context margin (standard Siamese padding rule)
        context_margin = 0.5 * (w + h)
        sz = np.sqrt((w + context_margin) * (h + context_margin))
        
        # Calculate cropping boundaries
        x1 = int(cx - sz / 2)
        y1 = int(cy - sz / 2)
        x2 = int(x1 + sz)
        y2 = int(y1 + sz)
        
        # Handle frame edge boundaries via zero padding
        img_h, img_w, _ = image.shape
        pad_x1 = max(0, -x1)
        pad_y1 = max(0, -y1)
        pad_x2 = max(0, x2 - img_w)
        pad_y2 = max(0, y2 - img_h)
        
        activated_crop = image[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
        
        if pad_x1 > 0 or pad_y1 > 0 or pad_x2 > 0 or pad_y2 > 0:
            activated_crop = cv2.copyMakeBorder(
                activated_crop, pad_y1, pad_y2, pad_x1, pad_x2, 
                cv2.BORDER_CONSTANT, value=0
            )
            
        # Ensure standard sizing even if floating point rounding makes it off by 1 pixel
        resized_crop = cv2.resize(activated_crop, (output_sz, output_sz))
        return resized_crop, (x1, y1, sz)

    def _generate_targets(self, search_bbox, crop_meta):
        """Generates ground truth tensors for the 32x32 prediction grid."""
        crop_x1, crop_y1, crop_sz = crop_meta
        sx, sy, sw, sh = search_bbox
        
        # Map absolute search coordinates relative to the crop window position
        rx = (sx - crop_x1) * (self.search_size / crop_sz)
        ry = (sy - crop_y1) * (self.search_size / crop_sz)
        rw = sw * (self.search_size / crop_sz)
        rh = sh * (self.search_size / crop_sz)
        
        # Calculate spatial cell scaling down to the tracking head grid
        stride = self.search_size / self.output_grid
        target_cx = (rx + rw / 2) / stride
        target_cy = (ry + rh / 2) / stride
        
        # Classification Target (Gaussian Heatmap Peak)
        cls_map = np.zeros((1, self.output_grid, self.output_grid), dtype=np.float32)
        grid_x, grid_y = np.meshgrid(np.arange(self.output_grid), np.arange(self.output_grid))
        
        sigma = 1.0
        dist_sq = (grid_x - target_cx)**2 + (grid_y - target_cy)**2
        cls_map[0] = np.exp(-dist_sq / (2 * sigma**2))
        
        # Regression Target (Distance offsets: Left, Top, Right, Bottom)
        reg_map = np.zeros((4, self.output_grid, self.output_grid), dtype=np.float32)
        for g_y in range(self.output_grid):
            for g_x in range(self.output_grid):
                pixel_x = g_x * stride + stride / 2
                pixel_y = g_y * stride + stride / 2
                
                reg_map[0, g_y, g_x] = pixel_x - rx       # Distance to Left boundary
                reg_map[1, g_y, g_x] = pixel_y - ry       # Distance to Top boundary
                reg_map[2, g_y, g_x] = (rx + rw) - pixel_x # Distance to Right boundary
                reg_map[3, g_y, g_x] = (ry + rh) - pixel_y # Distance to Bottom boundary
                
        return torch.tensor(cls_map), torch.tensor(reg_map)

    def __getitem__(self, idx):
        seq_path = random.choice(self.sequences)
        img_dir = os.path.join(seq_path, 'images')
        lbl_dir = os.path.join(seq_path, 'labels')
        
        all_frames = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        
        # Ensure sequence is long enough
        if len(all_frames) < 20:
            return self.__getitem__(random.randint(0, self.__len__() - 1))
            
        # Search frame is 1-12 ticks ahead
        idx_z = random.randint(0, len(all_frames) - 15)
        idx_x = idx_z + random.randint(1, 12) 
        
        frame_z_name = all_frames[idx_z]
        frame_x_name = all_frames[idx_x]
        
        # Load Template components
        img_z = cv2.imread(os.path.join(img_dir, frame_z_name))
        label_z_path = os.path.join(lbl_dir, frame_z_name.replace('.jpg', '.txt'))
        bbox_z = self._parse_yolo_label(label_z_path, img_z.shape[1], img_z.shape[0])
            
        # Load Search components
        img_x = cv2.imread(os.path.join(img_dir, frame_x_name))
        label_x_path = os.path.join(lbl_dir, frame_x_name.replace('.jpg', '.txt'))
        bbox_x = self._parse_yolo_label(label_x_path, img_x.shape[1], img_x.shape[0])
            
        # Fallback handling for missing/empty annotations
        if bbox_z is None or bbox_x is None:
            return self.__getitem__(random.randint(0, self.__len__() - 1))
            
        # Generate Siamese crops
        crop_z, _ = self._crop_and_pad(img_z, bbox_z, self.template_size)
        crop_x, crop_meta = self._crop_and_pad(img_x, bbox_x, self.search_size)
        
        # Generate ground-truth learning metrics
        gt_cls, gt_reg = self._generate_targets(bbox_x, crop_meta)
        
        return self.to_tensor(crop_z), self.to_tensor(crop_x), gt_cls, gt_reg


# ==========================================
# Execution and Testing Block
# ==========================================
if __name__ == "__main__":
    # Point this to the root where vid1, vid2, etc. are stored
    DATASET_ROOT = os.path.expanduser("~/aot-dataset2/tracker dataset")
    
    # Initialize Dataset
    dataset = SiameseTrackingDataset(
        sequence_root=DATASET_ROOT,
        template_size=127,
        search_size=255,
        output_grid=32
    )
    
    # Initialize DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=8, 
        shuffle=True, 
        num_workers=4,
        drop_last=True
    )
    
    print(f"Dataset loaded. Total epoch samples: {len(dataset)}")
    
    # Test a single batch iteration
    for batch_idx, (template, search, cls_target, reg_target) in enumerate(dataloader):
        print(f"\nBatch {batch_idx + 1} Shapes:")
        print(f"Template Image:   {template.shape}  # (B, C, H, W)")
        print(f"Search Image:     {search.shape}  # (B, C, H, W)")
        print(f"Classification GT:{cls_target.shape}   # (B, 1, Grid, Grid)")
        print(f"Regression GT:    {reg_target.shape}   # (B, 4, Grid, Grid)")
        
        # Break after testing the first batch successfully
        break
    
    print("\nDataloader pipeline is functioning correctly!")