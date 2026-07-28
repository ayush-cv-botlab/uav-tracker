import cv2
import os
import glob

def main():
    # Define your base directories
    video_dir = os.path.expanduser("~/uav-detr/UAVDETR/nps-dataset/Videos-30fps")
    label_dir = os.path.expanduser("~/uav-detr/UAVDETR/nps-dataset/label")
    output_base_dir = os.path.expanduser("~/aot-dataset2/tracker dataset")

    # Ensure output base directory exists
    os.makedirs(output_base_dir, exist_ok=True)

    # Get all .mov video files
    video_files = glob.glob(os.path.join(video_dir, "*.mov"))

    if not video_files:
        print(f"No videos found in {video_dir}")
        return

    for video_path in video_files:
        filename = os.path.basename(video_path)
        name, _ = os.path.splitext(filename)
        
        # Extract clip number (e.g., "Clip_1" -> 1)
        try:
            clip_num = int(name.split('_')[1])
        except (IndexError, ValueError):
            print(f"Skipping {filename}: Could not parse clip number.")
            continue
        
        # Find corresponding padded label file (e.g., 1 -> "Clip_001.txt")
        label_filename = f"Clip_{clip_num:03d}.txt"
        label_path = os.path.join(label_dir, label_filename)
        
        if not os.path.exists(label_path):
            print(f"Warning: Label {label_filename} not found for {filename}. Skipping.")
            continue
            
        # Create output directories: vid{i}/images and vid{i}/labels
        vid_out_dir = os.path.join(output_base_dir, f"vid{clip_num}")
        img_out_dir = os.path.join(vid_out_dir, "images")
        lbl_out_dir = os.path.join(vid_out_dir, "labels")
        
        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(lbl_out_dir, exist_ok=True)
        
        # Parse ground truth labels into a dictionary grouped by frame_id
        # File format: frame_id, obj_id, x_min, y_min, x_max, y_max
        frame_labels = {}
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 6:
                    continue
                
                frame_id = int(parts[0])
                x_min = float(parts[2])
                y_min = float(parts[3])
                x_max = float(parts[4])
                y_max = float(parts[5])
                
                if frame_id not in frame_labels:
                    frame_labels[frame_id] = []
                frame_labels[frame_id].append((x_min, y_min, x_max, y_max))
                
        # Open video 
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening video {video_path}. Skipping.")
            continue
            
        img_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        img_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Assuming frame IDs in the text file are 1-indexed based on standard MOT format
        current_frame = 1 
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Create a 6-digit padded string for filenames (e.g., "000001")
            frame_name = f"{current_frame:06d}"
            img_save_path = os.path.join(img_out_dir, f"{frame_name}.jpg")
            lbl_save_path = os.path.join(lbl_out_dir, f"{frame_name}.txt")
            
            # Save frame as JPG
            cv2.imwrite(img_save_path, frame)
            
            # Save corresponding YOLO txt file
            with open(lbl_save_path, 'w') as lf:
                if current_frame in frame_labels:
                    for box in frame_labels[current_frame]:
                        x_min, y_min, x_max, y_max = box
                        
                        # Clamp values between 0 and image dimensions to fix negative coordinates
                        x_min = max(0.0, x_min)
                        y_min = max(0.0, y_min)
                        x_max = min(float(img_width), x_max)
                        y_max = min(float(img_height), y_max)
                        
                        # Convert to YOLO format (center_x, center_y, width, height)
                        w = x_max - x_min
                        h = y_max - y_min
                        x_center = x_min + (w / 2.0)
                        y_center = y_min + (h / 2.0)
                        
                        # Normalize against image dimensions (YOLO requirement)
                        x_center /= img_width
                        y_center /= img_height
                        w /= img_width
                        h /= img_height
                        
                        class_id = 0 # Default single class for tracking
                        
                        # Write the row
                        lf.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                        
            current_frame += 1
            
        cap.release()
        print(f"Processed {filename} -> vid{clip_num} ({current_frame-1} frames saved)")

    print("All processing complete!")

if __name__ == "__main__":
    main()
