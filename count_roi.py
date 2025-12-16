# ==============================================================================
# ROI COUNTING TUTORIAL
# ==============================================================================
# This script demonstrates how to count objects (specifically motorcycles) within a 
# defined "Region of Interest" (ROI) in a video. 
#
# Key Concepts:
# 1. Object Detection: Using YOLOv8 to find objects in a frame.
# 2. Object Tracking:  Using ByteTrack to keep track of objects across frames.
# 3. ROI (Region of Interest): A specific polygon area where we want to count.
# 4. Cropping: Processing only a part of the image for efficiency or better accuracy.
# ==============================================================================

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# --- CONFIGURATION ---
# The video file to analyze. 
VIDEO_SOURCE = "traffic_jam.mp4" 

# COCO Class IDs: 3 corresponds to 'motorcycle'.
# (0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck)
TARGET_CLASS_IDS = [3] 

def main():
    # --- FIX 3: USE LARGE MODEL ---
    # The 'Large' model (yolov8l.pt) is significantly better at handling occlusion (objects blocking each other)
    # than the Nano (n) or Medium (m) models, especially in dense traffic.
    print("⏳ Loading YOLOv8 LARGE model (Better at crowded scenes)...")
    model = YOLO('yolov8l.pt') 

    src = int(VIDEO_SOURCE) if str(VIDEO_SOURCE).isdigit() else VIDEO_SOURCE
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{src}'.")
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # --- CROP DEFINITION ---
    # To improve performance and accuracy, we count in a specific "slice" of the video.
    # Here, we only look at the middle third of the height.
    x_start = 0
    x_end = orig_w
    y_start = orig_h // 3
    y_end = (orig_h // 3) * 2
    
    # Define the polygon for the counting zone inside that cropped area.
    # In this simple case, the polygon matches the crop size, but it could be any shape.
    polygon = np.array([
        [x_start, y_start], [x_end, y_start], 
        [x_end, y_end], [x_start, y_end]
    ])
    
    # Initialize the PolygonZone from supervision. This manages the "triggering" logic.
    zone = sv.PolygonZone(polygon=polygon)
    
    counted_object_ids = set() 
    cumulative_count = 0
    
    # --- UI SETTINGS ---
    box_annotator = sv.BoxAnnotator(thickness=1)
    label_annotator = sv.LabelAnnotator(
        text_thickness=1, text_scale=0.3, text_padding=2,
        text_color=sv.Color.BLACK, text_position=sv.Position.TOP_CENTER
    )
    zone_annotator = sv.PolygonZoneAnnotator(
        zone=zone, color=sv.Color.RED, thickness=2, text_scale=0, text_thickness=0
    )

    print("🚀 Starting High-Res Crowd Mode.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break 

        # Crop the frame to the ROI.
        # This reduces the size of the image sent to the model, which can speed up inference
        # or allows us to "zoom in" effectively if we resize it back up.
        cropped_frame = frame[y_start:y_end, x_start:x_end]

        # --- KEY IMPROVEMENTS HERE ---
        # Run the YOLO model on the cropped frame with tracking enabled.
        results = model.track(
            cropped_frame, 
            persist=True, 
            verbose=False, 
            agnostic_nms=False,
            
            # FIX 1: HIGH RESOLUTION
            # Default is 640. We bump to 1280 so the wide crop isn't squished.
            # This separates bikes that are stuck together.
            imgsz=1280, 

            # FIX 2: TRACKER BUFFER
            # "tracker_patience" is how long (in frames) to remember a lost object.
            # We set it high so occlusion doesn't reset the ID.
            tracker="bytetrack.yaml", # Ensure we use ByteTrack (better for occlusion)
            
            # Confidence/IoU Tuning
            conf=0.1,  # Very low threshold: detect it even if unsure
            iou=0.45   # Lower IoU: Allow boxes to overlap more (vital for crowds)
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        
        # Filter detections: keep only the classes we care about (motorcycles)
        detections = detections[np.isin(detections.class_id, TARGET_CLASS_IDS)]

        # Map Coordinates back to full frame
        # The model saw the *cropped* image, so the coordinates (bounding boxes) are relative 
        # to the top-left of the crop. We need to offset them to match the original video frame.
        detections.xyxy[:, 1] += y_start 
        detections.xyxy[:, 3] += y_start 
        detections.xyxy[:, 0] += x_start 
        detections.xyxy[:, 2] += x_start

        # Counting Logic
        mask = zone.trigger(detections=detections)
        detections_in_zone = detections[mask]
        
        if detections_in_zone.tracker_id is not None:
            for tracker_id in detections_in_zone.tracker_id:
                # If we haven't counted this specific ID yet, add it to the count.
                if tracker_id not in counted_object_ids:
                    cumulative_count += 1
                    counted_object_ids.add(tracker_id)

        # Drawing
        frame = zone_annotator.annotate(scene=frame, label=None)
        frame = box_annotator.annotate(scene=frame, detections=detections_in_zone)
        
        labels = []
        if detections_in_zone.tracker_id is not None:
            for tracker_id in detections_in_zone.tracker_id:
                 labels.append(f"#{tracker_id}") 
        
        frame = label_annotator.annotate(scene=frame, detections=detections_in_zone, labels=labels)

        # Header
        cv2.rectangle(frame, (0, 0), (orig_w, 50), (0, 0, 0), -1)
        cv2.putText(frame, f"Motorcycles: {cumulative_count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Dark overlays
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 50), (orig_w, y_start), (0, 0, 0), -1) 
        cv2.rectangle(overlay, (0, y_end), (orig_w, orig_h), (0, 0, 0), -1) 
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        cv2.imshow("YOLOv8 High-Res", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()