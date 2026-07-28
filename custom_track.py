import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

# ==========================================
# 1. THE MODEL ARCHITECTURE (Exact same as training)
# ==========================================
class RepVGGTrainingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.rbr_dense = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.rbr_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.rbr_identity = nn.BatchNorm2d(in_channels) if out_channels == in_channels and stride == 1 else None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        id_out = 0 if self.rbr_identity is None else self.rbr_identity(x)
        return self.relu(self.rbr_dense(x) + self.rbr_1x1(x) + id_out)

class RepVGGBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = RepVGGTrainingBlock(3, 64, stride=2)
        self.stage2 = RepVGGTrainingBlock(64, 128, stride=2)
        self.stage3 = RepVGGTrainingBlock(128, 256, stride=2)
        
    def forward(self, x):
        return self.stage3(self.stage2(self.stage1(x)))

class DepthwiseXCorr(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, z, x):
        B, C, Hz, Wz = z.size()
        _, _, Hx, Wx = x.size()
        out = F.conv2d(F.pad(x.view(1, B * C, Hx, Wx), (Wz//2, Wz//2, Hz//2, Hz//2)), 
                       z.view(B * C, 1, Hz, Wz), groups=B * C)
        out = out.view(B, C, out.size(2), out.size(3))
        return F.interpolate(out, size=(32, 32), mode='bilinear', align_corners=False)

class TrackingHead(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        self.cls_branch = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )
        self.reg_branch = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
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
        return self.head(self.neck(self.backbone(template), self.backbone(search)))

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def parse_yolo_label(label_path, img_w, img_h):
    if not os.path.exists(label_path): return None
    with open(label_path, 'r') as f:
        lines = f.readlines()
        if not lines: return None
        _, xc, yc, w, h = map(float, lines[0].strip().split())
        return [int((xc - w/2) * img_w), int((yc - h/2) * img_h), int(w * img_w), int(h * img_h)]

def crop_and_pad(image, bbox, output_sz):
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    sz = np.sqrt((w + 0.5 * (w + h)) * (h + 0.5 * (w + h)))
    x1, y1 = int(cx - sz / 2), int(cy - sz / 2)
    x2, y2 = int(x1 + sz), int(y1 + sz)
    
    img_h, img_w, _ = image.shape
    pad_x1, pad_y1 = max(0, -x1), max(0, -y1)
    pad_x2, pad_y2 = max(0, x2 - img_w), max(0, y2 - img_h)
    
    crop = image[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
    if pad_x1 > 0 or pad_y1 > 0 or pad_x2 > 0 or pad_y2 > 0:
        crop = cv2.copyMakeBorder(crop, pad_y1, pad_y2, pad_x1, pad_x2, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(crop, (output_sz, output_sz)), (x1, y1, sz)

# def decode_prediction(cls_pred, reg_pred, crop_meta):
#     """Converts the 32x32 heatmaps back into original image pixel coordinates."""
#     # 1. Apply Sigmoid to get probability (0 to 1)
#     cls_map = torch.sigmoid(cls_pred[0, 0]).cpu().detach().numpy()
    
#     # 2. Find the grid cell with the highest confidence
#     grid_y, grid_x = np.unravel_index(cls_map.argmax(), cls_map.shape)
#     confidence = cls_map[grid_y, grid_x]
    
#     # 3. Extract the 4 distance values (Left, Top, Right, Bottom) at that cell
#     reg_map = reg_pred[0].cpu().detach().numpy()
#     l, t, r, b = reg_map[:, grid_y, grid_x]
    
#     # 4. Map the grid cell back to the 255x255 search crop space
#     stride = 255.0 / 32.0
#     pixel_x = grid_x * stride + stride / 2.0
#     pixel_y = grid_y * stride + stride / 2.0
    
#     search_x = pixel_x - l
#     search_y = pixel_y - t
#     search_w = (pixel_x + r) - search_x
#     search_h = (pixel_y + b) - search_y
    
#     # 5. Scale the 255x255 coordinates back to the original image space
#     crop_x1, crop_y1, crop_sz = crop_meta
#     scale = crop_sz / 255.0
    
#     orig_x = int(crop_x1 + search_x * scale)
#     orig_y = int(crop_y1 + search_y * scale)
#     orig_w = int(search_w * scale)
#     orig_h = int(search_h * scale)
    
#     return [orig_x, orig_y, orig_w, orig_h], confidence

def decode_prediction(cls_pred, reg_pred, crop_meta):
    """Converts the 32x32 heatmaps back into original image pixel coordinates with Cosine Windowing."""
    # 1. Apply Sigmoid to get probability (0 to 1)
    cls_map = torch.sigmoid(cls_pred[0, 0]).cpu().detach().numpy()
    
    # --- NEW: APPLY COSINE (HANNING) WINDOW ---
    # Create a 32x32 2D bell curve (1.0 in center, fading to 0.0 at edges)
    hanning_1d = np.hanning(32)
    hanning_2d = np.outer(hanning_1d, hanning_1d)
    
    # Blend the network's prediction with the physics penalty (e.g., 50% network, 50% penalty)
    window_influence = 0.4 
    cls_map = (1 - window_influence) * cls_map + window_influence * hanning_2d
    # ------------------------------------------
    
    # 2. Find the grid cell with the highest confidence
    grid_y, grid_x = np.unravel_index(cls_map.argmax(), cls_map.shape)

    
    # We report the original confidence (without the penalty) for the recovery logic
    original_conf_map = torch.sigmoid(cls_pred[0, 0]).cpu().detach().numpy()
    confidence = original_conf_map[grid_y, grid_x]
    
    # 3. Extract the 4 distance values at that cell
    reg_map = reg_pred[0].cpu().detach().numpy()
    l, t, r, b = reg_map[:, grid_y, grid_x]
    
    # 4. Map the grid cell back to the 255x255 search crop space
    stride = 255.0 / 32.0
    pixel_x = grid_x * stride + stride / 2.0
    pixel_y = grid_y * stride + stride / 2.0
    
    search_x = pixel_x - l
    search_y = pixel_y - t
    search_w = (pixel_x + r) - search_x
    search_h = (pixel_y + b) - search_y
    
    # 5. Scale the 255x255 coordinates back to the original image space
    crop_x1, crop_y1, crop_sz = crop_meta
    scale = crop_sz / 255.0
    
    orig_x = int(crop_x1 + search_x * scale)
    orig_y = int(crop_y1 + search_y * scale)
    orig_w = int(search_w * scale)
    orig_h = int(search_h * scale)
    orig_cx = int(crop_x1 + pixel_x * scale)
    orig_cy = int(crop_y1 + pixel_y * scale)
    # print(f"Highest Conf Peak (OpenCV Pixel Coordinates) -> X: {orig_cx}, Y: {orig_cy}")
    return [orig_x, orig_y, orig_w, orig_h], confidence, orig_cx, orig_cy

# ==========================================
# 3. MAIN INFERENCE LOOP
# ==========================================
def main():
    # --- SETTINGS ---
    WEIGHTS_PATH = "repvgg_tracker_final.pth"
    SEQ_DIR = "/home/ayushkumar/CUAS/mav-vid-dataset/mav_vid_dataset/val/test"  # Test on vid1
    RECOVERY_THRESHOLD = 0.05  # If confidence drops below 60%, load GT
    traj=[]
    traj_gt=[]

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # --- LOAD MODEL ---
    model = SiameseRepVGGTracker().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()  # Set to inference mode (disables dropout, fixes batchnorm)
    print("Model loaded successfully.")

    # --- LOAD SEQUENCE ---
    img_dir = os.path.join(SEQ_DIR, 'images')
    lbl_dir = os.path.join(SEQ_DIR, 'labels')
    frames = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
    
    template_tensor = None
    prev_bbox = None
    is_initialized = False  # NEW: Track if we have found our first target yet
    count=0
    for i, frame_name in enumerate(frames):
        img_path = os.path.join(img_dir, frame_name)
        lbl_path = os.path.join(lbl_dir, frame_name.replace('.jpg', '.txt').replace('.png', '.txt'))
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        
        img_h, img_w = frame.shape[:2]
        gt_bbox = parse_yolo_label(lbl_path, img_w, img_h)
        
        
        # 1. INITIALIZATION: Loop until we find the first frame with a GT
        if not is_initialized:
            if gt_bbox is None:
                print(f"Skipping {frame_name}: No Ground Truth available yet.")
                continue  # Skip to the next frame
                
            # We found the first GT! Lock it in as the Template.
            prev_bbox = gt_bbox
            crop_z, _ = crop_and_pad(frame, gt_bbox, 127)
            template_tensor = transform(crop_z).unsqueeze(0).to(device)
            is_initialized = True
            
            print(f"Tracker Initialized from GT on {frame_name}.")
            
            # Draw the initialization box and show it
            gx, gy, gw, gh = gt_bbox
            traj.append((gx+int(gw/2),gy+int(gh/2)))
            traj_gt.append((gx+int(gw/2),gy+int(gh/2)))

            cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (255, 0, 0), 2)
            cv2.putText(frame, "INIT (GT)", (gx, gy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.imshow("Siamese Tracker", frame)
            cv2.waitKey(30)
            continue # Move to the next frame to actually start tracking
            
        # 2. TRACKING (Frame 1+ after initialization)
        status_text = "Tracking"
        color = (0, 255, 0) # Green for normal tracking
        
        # Crop the search area based on where the drone was in the LAST frame
        crop_x, crop_meta = crop_and_pad(frame, prev_bbox, 255)
        search_tensor = transform(crop_x).unsqueeze(0).to(device)
        
        # Run inference
        with torch.no_grad():
            cls_pred, reg_pred = model(template_tensor, search_tensor)
            
        # Decode the network output back to absolute pixel coordinates
        pred_bbox, confidence, cls_pred_x, cls_pred_y = decode_prediction(cls_pred, reg_pred, crop_meta)
        
        # 3. GT RECOVERY LOGIC
        if confidence < RECOVERY_THRESHOLD and gt_bbox is not None:
            # print(f"CONFIDENCE{confidence}")
            # status_text = f"LOST (Conf: {confidence:.2f}) -> RECOVERED from GT"
            color = (0, 0, 255) # Red to indicate a recovery happened
            count+=1
            # Reset our tracking anchor to the GT box
            prev_bbox = gt_bbox
            # Extract a fresh template so the network learns what it looks like now
            crop_z, _ = crop_and_pad(frame, gt_bbox, 127)
            template_tensor = transform(crop_z).unsqueeze(0).to(device)
        else:
            status_text = f"Tracking (Conf: {confidence:.2f})"
            prev_bbox = pred_bbox  # Update position for the next frame
            gx, gy, gw, gh = gt_bbox
            error=((cls_pred_x-gx-gw/2)**2+(cls_pred_y-gy-gh/2)**2)**0.5
            # if error<50.0:
            traj.append((cls_pred_x,cls_pred_y))
            for i in range(1, len(traj)):
                cv2.line(frame, traj[i - 1], traj[i], (0, 140, 255), 2)
            # print(f"error = {cls_pred_x, gx+gw/2}-----{cls_pred_y, gy+gh/2}")
            print(f"frame={i}, error = {error}")
        
        # 4. VISUALIZATION
        x, y, w, h = prev_bbox
        # cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Show GT in blue for comparison if it exists
        if gt_bbox is not None:
            traj_gt.append((gx+int(gw/2),gy+int(gh/2)))
            for i in range(1, len(traj_gt)):
                cv2.line(frame, traj_gt[i - 1], traj_gt[i], (255, 0, 255), 2)

            cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (255, 0, 0), 1)
            cv2.putText(frame, "GT", (gx, gy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        cv2.imshow("Siamese Tracker", frame)
        
        # Press 'q' to quit early
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    print("Sequence complete.")
    print(count/i)

if __name__ == "__main__":
    main()