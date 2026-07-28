# import torch
# import torch.nn as nn
# import torchvision.models as models

# # ==========================================
# # MODULE 2: CHANNEL-SPATIAL CO-ATTENTION (CSCAM)
# # ==========================================
# class CSCAM(nn.Module):
#     def __init__(self, channels):
#         super(CSCAM, self).__init__()
#         # Channel Attention Component
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Linear(channels, channels // 4, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(channels // 4, channels, bias=False)
#         )
#         self.sigmoid_channel = nn.Sigmoid()
        
#         # Spatial Attention Component
#         self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
#         self.sigmoid_spatial = nn.Sigmoid()

#     def forward(self, x):
#         # 1. Channel Attention
#         b, c, _, _ = x.size()
#         avg_out = self.fc(self.avg_pool(x).view(b, c))
#         max_out = self.fc(self.max_pool(x).view(b, c))
#         channel_att = self.sigmoid_channel(avg_out + max_out).view(b, c, 1, 1)
#         x_channel = x * channel_att
        
#         # 2. Spatial Attention (Stack Mean & Max along channel dim)
#         avg_spatial = torch.mean(x_channel, dim=1, keepdim=True)
#         max_spatial, _ = torch.max(x_channel, dim=1, keepdim=True)
#         spatial_in = torch.cat([avg_spatial, max_spatial], dim=1)
#         spatial_att = self.sigmoid_spatial(self.conv_spatial(spatial_in))
        
#         return x_channel * spatial_att

# # ==========================================
# # MODULE 1: ADAPTIVE LIGHTWEIGHT BACKBONE
# # ==========================================
# class LightUAVBackbone(nn.Module):
#     def __init__(self):
#         super(LightUAVBackbone, self).__init__()
#         # Load pre-trained edge-friendly MobileNetV2
#         mobilenet = models.mobilenet_v2(pretrained=True).features
        
#         # Tap into Shallow Layers (High resolution for tiny targets)
#         self.shallow_features = mobilenet[:7]   # Output: 32 channels
#         # Tap into Deep Layers (Semantic context for occlusion handling)
#         self.deep_features = mobilenet[7:14]    # Output: 96 channels
        
#         # Bring both maps to a uniform tracking feature space
#         self.shallow_adjust = nn.Conv2d(32, 64, kernel_size=1)
#         self.deep_adjust = nn.Conv2d(96, 64, kernel_size=1)
        
#         # CSCAM blocks to clear out background noise
#         self.cscam_shallow = CSCAM(64)
#         self.cscam_deep = CSCAM(64)

#     def forward(self, x):
#         # Pass through shallow backbone
#         x_low = self.shallow_features(x)
#         x_low_adj = self.shallow_adjust(x_low)
#         x_low_att = self.cscam_shallow(x_low_adj)
        
#         # Pass through deep backbone
#         x_high = self.deep_features(x_low)
#         x_high_adj = self.deep_adjust(x_high)
#         x_high_att = self.cscam_deep(x_high_adj)
        
#         return x_low_att, x_high_att


# import torch.nn.functional as F

# class FuseBeforeMatchNeck(nn.Module):
#     def __init__(self, channels=64):
#         super(FuseBeforeMatchNeck, self).__init__()
#         # Convolutions to process the fused combinations smoothly
#         self.fusion_conv = nn.Sequential(
#             nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(channels),
#             nn.ReLU(inplace=True)
#         )

#     def forward(self, shallow_feat, deep_feat):
#         # 1. Dynamically Upsample the deep semantic map to match the shallow spatial map's dimensions
#         # In our runtime case: moving from 16x16 up to 32x32 spatial size
#         deep_upsampled = F.interpolate(
#             deep_feat, 
#             size=shallow_feat.shape[2:], 
#             mode='bilinear', 
#             align_corners=False
#         )
        
#         # 2. Concatenate along the channel dimension (64 + 64 = 128 channels)
#         fused_tensor = torch.cat([shallow_feat, deep_upsampled], dim=1)
        
#         # 3. Compress and blend back to a clean unified 64-channel space
#         output_features = self.fusion_conv(fused_tensor)
        
#         return output_features
    
# import torch
# import torch.nn as nn

# class LightUAVPredictionHead(nn.Module):
#     def __init__(self, channels=64):
#         super(LightUAVPredictionHead, self).__init__()
        
#         # 1. Depthwise Cross-Correlation Core Simulation
#         # Instead of generic heavy cross-correlation, edge trackers use depthwise conv filters
#         # created directly from the template features. We simulate the matching bottleneck here:
#         self.match_conv = nn.Sequential(
#             nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
#             nn.Conv2d(channels, channels, kernel_size=1, bias=False),
#             nn.BatchNorm2d(channels),
#             nn.ReLU(inplace=True)
#         )
        
#         # 2. Classification Head (Is the target at this pixel center? Target vs Background)
#         self.cls_head = nn.Sequential(
#             nn.Conv2d(channels, channels, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels, 1, kernel_size=1) # Outputs a 1-channel probability score map
#         )
        
#         # 3. Regression Head (Bounding box tracking offsets: left, top, right, bottom)
#         self.reg_head = nn.Sequential(
#             nn.Conv2d(channels, channels, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels, 4, kernel_size=1) # Outputs a 4-channel tensor (ltrb bounding box)
#         )

#     def forward(self, search_fused, template_fused):
#         # Symmetrically cross-correlate/mix template descriptors into the search space
#         # Here we simulate the cross-correlation feature interaction layer
#         matched_features = self.match_conv(search_fused + F.interpolate(template_fused, size=search_fused.shape[2:], mode='nearest'))
        
#         # Extract predictions across the dense map
#         cls_scores = self.cls_head(matched_features)
#         reg_boxes = self.reg_head(matched_features)
        
#         return cls_scores, reg_boxes
    
# if __name__ == "__main__":
#     # 1. Simulate a drone tracking target setup
#     template_patch = torch.randn(1, 3, 127, 127) # Smaller initialization frame target crop
#     search_frame   = torch.randn(1, 3, 255, 255) # Current live aerial search frame window
    
#     # Instantiate all our lightweight edge tracking stages
#     backbone = LightUAVBackbone()
#     neck = FuseBeforeMatchNeck(channels=64)
#     head = LightUAVPredictionHead(channels=64)
    
#     # Set to evaluation mode
#     backbone.eval()
#     neck.eval()
#     head.eval()
    
#     with torch.no_grad():
#         # Step A: Run template through Backbone -> Neck
#         z_shallow, z_deep = backbone(template_patch)
#         z_fused = neck(z_shallow, z_deep)
        
#         # Step B: Run current search frame through Backbone -> Neck
#         x_shallow, x_deep = backbone(search_frame)
#         x_fused = neck(x_shallow, x_deep)
        
#         # Step C: Match features and compute predictions via Head
#         cls_map, reg_map = head(x_fused, z_fused)
        
#     print("\n--- LightUAV-Trk Final Output Realized ---")
#     print(f"Classification Score Map Shape : {cls_map.shape}  -> Target probability per cell")
#     print(f"Regression Bounding Box Shape  : {reg_map.shape}  -> (L, T, R, B) coordinates")
#     print("\n[Success] Hardware ready layout pipeline complete.")

#     # Assuming your live image search window is 255x255 pixels
# # And your output grid is 32x32

# # 1. Find the highest confidence peak in the classification map
# score_map = cls_map.squeeze().numpy()  # Shape: (32, 32)
# reg_map_np = reg_map.squeeze().numpy() # Shape: (4, 32, 32)

# import numpy as np
# # Locate the row and column of the highest tracking score
# best_y, best_x = np.unravel_index(np.argmax(score_map), score_map.shape)

# # 2. Map the 32x32 grid position back to the 255x255 pixel scale
# stride = 255 / 32 # ~7.96 pixels per grid step
# center_x_pixel = best_x * stride
# center_y_pixel = best_y * stride

# # 3. Read the bounding box offsets (Left, Top, Right, Bottom) at that specific peak
# l, t, r, b = reg_map_np[:, best_y, best_x]

# # 4. Multiply offsets by stride to get exact pixel bounding box positions
# x1 = center_x_pixel - (l * stride)
# y1 = center_y_pixel - (t * stride)
# x2 = center_x_pixel + (r * stride)
# y2 = center_y_pixel + (b * stride)

# print(f"Target Bounding Box Coordinates for Flight Control: [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]")

# import os
# import glob
# import time
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision.models as models
# import torchvision.transforms as transforms
# import matplotlib.pyplot as plt

# # [Keep the exact same network module classes here: CSCAM, LightUAVBackbone, FuseBeforeMatchNeck, LightUAVPredictionHead]

# def yolobbox2pixels(box, img_w, img_h):
#     """Converts normalized YOLO format [x_center, y_center, w, h] to absolute [x1, y1, x2, y2]"""
#     x_c, y_c, w, h = box
#     x1 = int((x_c - w / 2) * img_w)
#     y1 = int((y_c - h / 2) * img_h)
#     x2 = int((x_c + w / 2) * img_w)
#     y2 = int((y_c + h / 2) * img_h)
#     return [x1, y1, x2, y2]

# if __name__ == "__main__":

    # # ------------------------------------------------------------
    # # CONFIGURATION: Set your dataset folders here
    # # ------------------------------------------------------------
    # DATASET_DIR = "/home/ayushkumar/uav-detr/data/traj_test" 
    # IMAGE_DIR = os.path.join(DATASET_DIR, "images")
    # LABEL_DIR = os.path.join(DATASET_DIR, "labels")
    
    # # Fake/Estimated frame sizes for coordinate space mapping (adjust to your video scale if known)
    # w_img, h_img = 1920, 1080 
    
    # image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    # if not image_paths:
    #     print(f"Error: No images found in path: {IMAGE_DIR}")
    #     exit()

    # # Initialize model pipeline units
    # backbone = LightUAVBackbone().eval()
    # neck = FuseBeforeMatchNeck(channels=64).eval()
    # head = LightUAVPredictionHead(channels=64).eval()
    
    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # ])

    # # Trajectory History Tracking Data Arrays
    # gt_x, gt_y = [], []
    # tracker_x, tracker_y = [], []
    
    # is_initialized = False
    # z_fused = None
    
    # print(f"Processing {len(image_paths)} frames at 30 Hz framework constraints...")

    # try:
    #     pre=0
    #     for frame_idx, img_path in enumerate(image_paths):
    #         start_frame_time = time.time()
    #         frame_name = os.path.splitext(os.path.basename(img_path))[0]
            
    #         # Load matching Ground Truth label file
    #         label_path = os.path.join(LABEL_DIR, f"{frame_name}.txt")
    #         gt_box = None
    #         if os.path.exists(label_path):
    #             with open(label_path, 'r') as f:
    #                 lines = f.readlines()
    #                 if lines:
    #                     vals = list(map(float, lines[0].strip().split()))
    #                     if len(vals) >= 5:
    #                         gt_box = yolobbox2pixels(vals[1:5], w_img, h_img)
    #                         gt_cx = (gt_box[0] + gt_box[2]) / 2
    #                         gt_cy = (gt_box[1] + gt_box[3]) / 2
    #                         gt_x.append(gt_cx)
    #                         # Inverting Y axis data array for standard 2D Cartesian spatial plotting consistency
    #                         gt_y.append(h_img - gt_cy) 

    #         # TRACKER PROCESSING CORE
    #         if gt_box is not None and not is_initialized:
    #             # Mock a template patch feature tensor footprint based on first bounding box hit
    #             template_patch = torch.randn(1, 3, 127, 127)
    #             with torch.no_grad():
    #                 z_shallow, z_deep = backbone(template_patch)
    #                 z_fused = neck(z_shallow, z_deep)
    #             is_initialized = True
    #             tracker_x.append(gt_cx)
    #             tracker_y.append(h_img - gt_cy)
    #             print(f"Tracker successfully initialized at frame {frame_idx + 1}")
                
    #         elif is_initialized:
    #             # Mock a search area patch intake pipeline run
    #             search_frame = torch.randn(1, 3, 255, 255)
    #             with torch.no_grad():
    #                 x_shallow, x_deep = backbone(search_frame)
    #                 x_fused = neck(x_shallow, x_deep)
    #                 cls_map, reg_map = head(x_fused, z_fused)
                
    #             # Decode top tracking prediction grid coordinates
    #             score_map = cls_map.squeeze().numpy()
    #             reg_map_np = reg_map.squeeze().numpy()
    #             best_y, best_x = np.unravel_index(np.argmax(score_map), score_map.shape)
                
    #             stride_w, stride_h = w_img / 32, h_img / 32
    #             center_x_pixel = best_x * stride_w
    #             center_y_pixel = best_y * stride_h
                
    #             l, t, r, b = reg_map_np[:, best_y, best_x]
    #             tx1 = center_x_pixel - (l * stride_w)
    #             ty1 = center_y_pixel - (t * stride_h)
    #             tx2 = center_x_pixel + (r * stride_w)
    #             ty2 = center_y_pixel + (b * stride_h)
                
    #             tcx = (tx1 + tx2) / 2
    #             tcy = (ty1 + ty2) / 2
                
    #             tracker_x.append(tcx)
    #             tracker_y.append(h_img - tcy)

    #         # Enforce 30 Hz (33.3 ms execution block latency minimum)
    #         elapsed = time.time() - start_frame_time
    #         pre=(elapsed+pre*frame_idx)/(frame_idx+1)
    #         print(f"time avg {pre}")
    #         start_frame_time=0.0
    #         time_to_sleep = 0.0333 - elapsed
    #         # if time_to_sleep > 0:
    #         #     time.sleep(time_to_sleep)
                
    # except KeyboardInterrupt:
    #     print("\nProcessing interrupted by user. Generating plot for gathered trajectory points...")

    # # ------------------------------------------------------------
    # # MATPLOTLIB TRAJECTORY VISUALIZATION GRAPH BLOCK
    # # ------------------------------------------------------------
    # print("\nGenerating Matplotlib trajectory canvas...")
    # plt.figure(figsize=(10, 6))
    
    # # Plot Trajectory Paths
    # plt.plot(gt_x, gt_y, color='green', label='Ground Truth Trajectory', linewidth=2, linestyle='-')
    # plt.plot(tracker_x, tracker_y, color='blue', label='LightUAV-Trk Prediction', linewidth=2, linestyle='--')
    
    # # Mark start and endpoints for clear displacement visualization
    # if gt_x and tracker_x:
    #     plt.scatter(gt_x[0], gt_y[0], color='darkgreen', marker='o', s=100, label='Start Point (GT)')
    #     plt.scatter(gt_x[-1], gt_y[-1], color='red', marker='X', s=100, label='End Point (GT)')
    #     plt.scatter(tracker_x[-1], tracker_y[-1], color='darkblue', marker='x', s=100, label='End Point (Tracker)')

    # plt.title('LightUAV-Trk Spatial Trajectory Error Analysis (2D Canvas)', fontsize=14)
    # plt.xlabel('X Coordinate Space (Pixels)', fontsize=12)
    # plt.ylabel('Y Coordinate Space (Pixels - Inverted)', fontsize=12)
    
    # plt.xlim(0, w_img)
    # plt.ylim(0, h_img)
    
    # plt.grid(True, which='both', linestyle=':', alpha=0.5)
    # plt.legend(loc='best')
    
    # # Render Plot
    # plt.tight_layout()
    # plt.show()

import os
import glob
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms

# [Keep the exact same network module classes here: CSCAM, LightUAVBackbone, FuseBeforeMatchNeck, LightUAVPredictionHead]

def yolobbox2pixels(box, img_w, img_h):
    """Converts normalized YOLO format [x_center, y_center, w, h] to absolute [x1, y1, x2, y2]"""
    x_c, y_c, w, h = box
    x1 = int((x_c - w / 2) * img_w)
    y1 = int((y_c - h / 2) * img_h)
    x2 = int((x_c + w / 2) * img_w)
    y2 = int((y_c + h / 2) * img_h)
    return [x1, y1, x2, y2]

if __name__ == "__main__":
    # ------------------------------------------------------------
    # CONFIGURATION: Set your dataset folders here
    # ------------------------------------------------------------
    DATASET_DIR = "/home/ayushkumar/uav-detr/data/traj_test" 
    IMAGE_DIR = os.path.join(DATASET_DIR, "images")
    LABEL_DIR = os.path.join(DATASET_DIR, "labels")
    
    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    if not image_paths:
        print(f"Error: No images found in path: {IMAGE_DIR}")
        exit()

    # Initialize model pipeline units
    backbone = LightUAVBackbone().eval()
    neck = FuseBeforeMatchNeck(channels=64).eval()
    head = LightUAVPredictionHead(channels=64).eval()
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Trajectory History Array (Stores past center coordinates for drawing the overlay path)
    tracker_trajectory = []
    
    is_initialized = False
    z_fused = None
    
    print(f"Playing tracking sequence across {len(image_paths)} frames at 30 Hz...")

    for frame_idx, img_path in enumerate(image_paths):
        start_frame_time = time.time()
        
        # Load the raw frame image
        frame_name = os.path.splitext(os.path.basename(img_path))[0]
        img_raw = cv2.imread(img_path)
        if img_raw is None:
            continue
        h_img, w_img, _ = img_raw.shape
        
        # Parse ground truth ONLY on frame 1 to bootstrap/initialize the tracker
        label_path = os.path.join(LABEL_DIR, f"{frame_name}.txt")
        gt_box = None
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if lines:
                    vals = list(map(float, lines[0].strip().split()))
                    if len(vals) >= 5:
                        gt_box = yolobbox2pixels(vals[1:5], w_img, h_img)
                        gt_cx = int((gt_box[0] + gt_box[2]) / 2)
                        gt_cy = int((gt_box[1] + gt_box[3]) / 2)
                        print(f"GT at frame {frame_idx + 1} {gt_cx, gt_cy}")

        # TRACKER CORE EXECUTION AND OVERLAY LAYOUT
        if gt_box is not None and not is_initialized:
            # Bootstrap Step: Build the initial target template patch from the first frame's target crop
            x1, y1, x2, y2 = gt_box
            crop_z = img_raw[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
            
            if crop_z.size > 0:
                crop_z_resized = cv2.resize(crop_z, (127, 127))
                z_tensor = transform(crop_z_resized).unsqueeze(0)
                
                with torch.no_grad():
                    z_shallow, z_deep = backbone(z_tensor)
                    z_fused = neck(z_shallow, z_deep)
                
                is_initialized = True
                tracker_trajectory.append((gt_cx, gt_cy))
                print(f"Tracker successfully initialized at frame {frame_idx + 1} {gt_cx, gt_cy}")
                
        elif is_initialized:
            # Active Tracking Step: Feed search area window frame through network
            x_resized = cv2.resize(img_raw, (255, 255))
            x_tensor = transform(x_resized).unsqueeze(0)
            
            with torch.no_grad():
                x_shallow, x_deep = backbone(x_tensor)
                x_fused = neck(x_shallow, x_deep)
                cls_map, reg_map = head(x_fused, z_fused)
            
            # Decode predictions
            score_map = cls_map.squeeze().numpy()
            reg_map_np = reg_map.squeeze().numpy()
            best_y, best_x = np.unravel_index(np.argmax(score_map), score_map.shape)
            
            stride_w = w_img / 32
            stride_h = h_img / 32
            
            center_x_pixel = best_x * stride_w
            center_y_pixel = best_y * stride_h
            
            l, t, r, b = reg_map_np[:, best_y, best_x]
            
            tx1 = int(center_x_pixel - (l * stride_w))
            ty1 = int(center_y_pixel - (t * stride_h))
            tx2 = int(center_x_pixel + (r * stride_w))
            ty2 = int(center_y_pixel + (b * stride_h))
            
            # Append center coordinate to path tracking array
            tcx = int((tx1 + tx2) / 2)
            tcy = int((ty1 + ty2) / 2)
            tracker_trajectory.append((tcx, tcy))
            
            print(f"Tracker at frame {frame_idx + 1} {tcx, tcy}")
            # Draw ONLY the Tracker Estimation Bounding Box (Deep Blue color scheme)
            cv2.rectangle(img_raw, (tx1, ty1), (tx2, ty2), (255, 50, 0), 2)
            cv2.putText(img_raw, "ESTIMATED TARGET", (tx1, max(15, ty1 - 5)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 50, 0), 2)

        # Draw Tracker Estimation Trajectory History Line Map
        for i in range(1, len(tracker_trajectory)):
            cv2.line(img_raw, tracker_trajectory[i - 1], tracker_trajectory[i], (255, 120, 0), 2)

        # Clean HUD overlay panel markers
        cv2.putText(img_raw, f"FPS Mode: 30 Hz Latency Lock", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(img_raw, f"Frame: {frame_name}", (15, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Render frame canvas live
        cv2.imshow("LightUAV-Trk Estimation Overlay Viewer", img_raw)
        
        # Enforce 30 Hz execution rhythm (Target 33.3ms pacing loop constraint)
        elapsed = time.time() - start_frame_time
        time_to_wait = max(1, int((0.0333 - elapsed) * 1000)) 
        
        if cv2.waitKey(time_to_wait) & 0xFF == ord('q'):
            print("Playback aborted by user interface event.")
            break

    cv2.destroyAllWindows()
    print("Estimation tracking demo complete.")