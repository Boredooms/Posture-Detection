import cv2
import time
import math as m
import os
try:
    import mediapipe as mp
except ImportError:
    print("mediapipe is not installed. Please install it using 'pip install mediapipe'")
    exit()
import numpy as np
import csv
from datetime import datetime

# Import functions from angle_calc.py
from angle_calc import angle_calc, rula_score, reba_score  # Assuming angle_calc.py is in the same directory

# --- Constants ---
WEBCAM_SOURCE = 0
# OUTPUT_VIDEO_PATH = 'output.mp4'
LOG_FILE_PATH = 'posture_log.csv'
NECK_ANGLE_THRESHOLD = 30  # Increased threshold for more tolerance
SHOULDER_ALIGNMENT_ANGLE_THRESHOLD = 15 # Increased threshold
BAD_POSTURE_WARNING_TIME = 5  # seconds
HAND_MOVEMENT_THRESHOLD = 25  # Slightly reduced for sensitivity
SMOOTHING_ALPHA = 0.5 # Smoothing factor for landmarks. Closer to 0 means more smoothing.
LANDMARK_VISIBILITY_THRESHOLD = 0.7 # Min visibility score to use a landmark
TILT_THRESHOLD_X = 40 # Max horizontal pixels for head to move from center
TILT_THRESHOLD_Y = 30 # Max vertical pixels for head to move from center
REFERENCE_POSTURE_FRAMES = 30 # Frames of good posture to set reference
CSV_LOG_PATH = 'posture_log.csv'  # Path to the CSV log file

def findDistance(x1, y1, x2, y2):
    dist = m.sqrt((x2-x1)*2 + (y2-y1)*2)
    return dist

# Calculate angle of a line with the vertical axis.
def findAngle(p1x, p1y, p2x, p2y):
    # Calculate the vector from p1 to p2
    dx = p2x - p1x
    dy = p2y - p1y
    
    # The vertical vector (pointing down in image coordinates)
    vertical_dx = 0
    vertical_dy = 1
    
    # Dot product of the two vectors
    dot_product = dx * vertical_dx + dy * vertical_dy
    
    # Magnitudes of the vectors
    mag_p1p2 = m.sqrt(dx**2 + dy**2)
    mag_vertical = m.sqrt(vertical_dx**2 + vertical_dy**2)
    
    # Angle in radians, then degrees
    if mag_p1p2 * mag_vertical == 0:
        return 0 # Avoid division by zero
    
    # Calculate the ratio for acos
    ratio = dot_product / (mag_p1p2 * mag_vertical)
    
    # Clamp the value to the valid range [-1.0, 1.0] to prevent math domain errors
    # due to floating point inaccuracies.
    ratio = max(-1.0, min(1.0, ratio))
    
    angle_rad = m.acos(ratio)
    angle_deg = m.degrees(angle_rad)
    
    return angle_deg

# Calculate angle of a line with the horizontal axis.
def findAngleWithHorizontal(p1x, p1y, p2x, p2y):
    dx = p2x - p1x
    dy = p2y - p1y
    angle_rad = m.atan2(dy, dx)
    angle_deg = m.degrees(angle_rad)
    return abs(angle_deg)

def sendWarning(message):
    # This is a placeholder function.
    print(f"Warning: {message}")
    pass

# Initialize frame counters.
good_frames = 0
bad_frames  = 0
 
# Font type.
font = cv2.FONT_HERSHEY_SIMPLEX
 
# Colors.
blue = (255, 127, 0)
red = (50, 50, 255)
green = (127, 255, 0)
yellow = (0, 255, 255)
pink = (255, 0, 255)
 
# Initialize mediapipe pose class.
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7, 
    model_complexity=2, # Use the most complex model for more landmarks and accuracy
    enable_segmentation=True # Enable background segmentation
)
mp_drawing = mp.solutions.drawing_utils # For drawing the skeleton
lmPose = mp_pose.PoseLandmark

# For webcam input.
cap = cv2.VideoCapture(WEBCAM_SOURCE, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()
 
# Meta.
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# frame_size = (width, height)
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Video writer.
# video_output = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, 20.0, frame_size)

# --- CSV Logging Setup ---
# Delete old log file if it exists
if os.path.exists(LOG_FILE_PATH):
    os.remove(LOG_FILE_PATH)

# Open, write header, and close immediately.
with open(LOG_FILE_PATH, 'w', newline='') as csv_file:
    csv_writer = csv.writer(csv_file)
    # Write header row
    csv_writer.writerow([
        'Timestamp', 'FPS', 'Good Time (s)', 'Bad Time (s)', 'RULA Score', 'REBA Score',
        'Neck Angle', 'Shoulder Alignment', 'Tilt Status', 'Is Good Posture'
    ])

# --- Landmark Smoothing & Tracking ---
smoothed_landmarks = {}
prev_l_wrist_pos = None
prev_r_wrist_pos = None
# --- Reference Posture Variables ---
reference_shldr_mid = None
reference_nose_pos = None
reference_set = False
good_posture_streak = 0

# Time variables for FPS calculation
prev_frame_time = 0

while cap.isOpened():
    # Capture frames.
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        break

    # Calculate FPS.
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time > 0 else 0
    prev_frame_time = new_frame_time

    # Get height and width of the frame.
    h, w = image.shape[:2]

    # Convert the BGR image to RGB.
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image and find landmarks.
    results = pose.process(image_rgb)

    # --- Background Segmentation ---
    if results.segmentation_mask is not None:
        # Create a condition where the segmentation mask is > 0.1
        condition = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.1
        # Create a blurred background image
        bg_image = cv2.GaussianBlur(image, (55, 55), 0)
        # Apply the segmentation mask to keep the person and blur the background
        image = np.where(condition, image, bg_image)

    # Draw the skeleton on the image
    if results.pose_landmarks:
        # mp_drawing.draw_landmarks(
        #     image,
        #     results.pose_landmarks,
        #     mp_pose.POSE_CONNECTIONS,
        #     mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
        #     mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
        # )

        landmarks = results.pose_landmarks.landmark

        # Prepare pose_list for angle_calc (normalized coordinates: [x, y, visibility])
        pose_list = []
        for lm in landmarks:
            pose_list.append([lm.x, lm.y, lm.z if hasattr(lm, 'z') else 0.0, lm.visibility])  # Include z or default to 0.0

        # Compute RULA and REBA scores using imported function
        rula_score_val, reba_score_val = angle_calc(pose_list)

        # --- Visibility Check ---
        posture_landmarks_visible = (
            landmarks[lmPose.LEFT_SHOULDER.value].visibility > LANDMARK_VISIBILITY_THRESHOLD and
            landmarks[lmPose.RIGHT_SHOULDER.value].visibility > LANDMARK_VISIBILITY_THRESHOLD and
            landmarks[lmPose.NOSE.value].visibility > LANDMARK_VISIBILITY_THRESHOLD
        )

        hands_landmarks_visible = (
            landmarks[lmPose.LEFT_WRIST.value].visibility > LANDMARK_VISIBILITY_THRESHOLD and
            landmarks[lmPose.RIGHT_WRIST.value].visibility > LANDMARK_VISIBILITY_THRESHOLD
        )

        if not posture_landmarks_visible:
            # No text on video, but log if needed
            # Reset trackers if person is not fully visible
            prev_l_wrist_pos = None
            prev_r_wrist_pos = None
            smoothed_landmarks = {}
        else:
            # --- Apply Smoothing ---
            for id, lm in enumerate(landmarks):
                if id not in smoothed_landmarks:
                    smoothed_landmarks[id] = np.array([lm.x, lm.y])
                else:
                    smoothed_landmarks[id] = SMOOTHING_ALPHA * np.array([lm.x, lm.y]) + (1 - SMOOTHING_ALPHA) * smoothed_landmarks[id]

            # Get smoothed coordinates
            l_shldr_x = int(smoothed_landmarks[lmPose.LEFT_SHOULDER.value][0] * w)
            l_shldr_y = int(smoothed_landmarks[lmPose.LEFT_SHOULDER.value][1] * h)
            r_shldr_x = int(smoothed_landmarks[lmPose.RIGHT_SHOULDER.value][0] * w)
            r_shldr_y = int(smoothed_landmarks[lmPose.RIGHT_SHOULDER.value][1] * h)
            nose_x = int(smoothed_landmarks[lmPose.NOSE.value][0] * w)
            nose_y = int(smoothed_landmarks[lmPose.NOSE.value][1] * h)

            # --- Center points for calculations ---
            shldr_mid_x, shldr_mid_y = (l_shldr_x + r_shldr_x) // 2, (l_shldr_y + r_shldr_y) // 2

            # --- Angle Calculations ---
            neck_inclination = findAngle(nose_x, nose_y, shldr_mid_x, shldr_mid_y)
            shoulder_alignment = findAngleWithHorizontal(l_shldr_x, l_shldr_y, r_shldr_x, r_shldr_y)

            # --- Determine posture for each body part and set colors ---
            neck_color = green if neck_inclination < NECK_ANGLE_THRESHOLD else red
            shoulder_angle_ok = (shoulder_alignment < SHOULDER_ALIGNMENT_ANGLE_THRESHOLD or abs(shoulder_alignment - 180) < SHOULDER_ALIGNMENT_ANGLE_THRESHOLD)
            shoulder_color = green if shoulder_angle_ok else red

            # --- Tilt Detection ---
            tilt_color = green # Default to green
            tilt_text = ""
            if reference_set:
                # Calculate current head offset from shoulder center
                current_offset_x = nose_x - shldr_mid_x
                current_offset_y = nose_y - shldr_mid_y
                
                # Get reference offset
                ref_offset_x = reference_nose_pos[0] - reference_shldr_mid[0]
                ref_offset_y = reference_nose_pos[1] - reference_shldr_mid[1]

                # Find how much the current offset has deviated from the reference
                tilt_x = abs(current_offset_x - ref_offset_x)
                tilt_y = abs(current_offset_y - ref_offset_y)

                if tilt_x > TILT_THRESHOLD_X:
                    tilt_color = red
                    tilt_text = "Leaning Sideways"
                elif tilt_y > TILT_THRESHOLD_Y:
                    tilt_color = red
                    tilt_text = "Leaning Forward/Back"
            else:
                # No text
                pass  # Explicitly do nothing, aligning with the comment
            # --- Hand Movement Detection (only if hands are visible) ---
            if hands_landmarks_visible:
                l_wrist_x = int(smoothed_landmarks[lmPose.LEFT_WRIST.value][0] * w)
                l_wrist_y = int(smoothed_landmarks[lmPose.LEFT_WRIST.value][1] * h)
                r_wrist_x = int(smoothed_landmarks[lmPose.RIGHT_WRIST.value][0] * w)
                r_wrist_y = int(smoothed_landmarks[lmPose.RIGHT_WRIST.value][1] * h)

                if prev_l_wrist_pos and prev_r_wrist_pos:
                    l_wrist_dist = findDistance(prev_l_wrist_pos[0], prev_l_wrist_pos[1], l_wrist_x, l_wrist_y)
                    r_wrist_dist = findDistance(prev_r_wrist_pos[0], prev_r_wrist_pos[1], r_wrist_x, r_wrist_y)
                    if l_wrist_dist > HAND_MOVEMENT_THRESHOLD or r_wrist_dist > HAND_MOVEMENT_THRESHOLD:
                        # No text on video
                        pass
                prev_l_wrist_pos = (l_wrist_x, l_wrist_y)
                prev_r_wrist_pos = (r_wrist_x, r_wrist_y)
            else:
                # No text on video
                prev_l_wrist_pos = None
                prev_r_wrist_pos = None

            # --- Overall posture assessment ---
            is_good_posture = (neck_color == green and shoulder_color == green and tilt_color == green)

            if is_good_posture:
                bad_frames = 0
                good_frames += 1
                if not reference_set:
                    good_posture_streak += 1
                    if good_posture_streak > REFERENCE_POSTURE_FRAMES:
                        # Set the reference points
                        reference_shldr_mid = (shldr_mid_x, shldr_mid_y)
                        reference_nose_pos = (nose_x, nose_y)
                        reference_set = True
                        good_posture_streak = 0 # Reset after setting
                        print("Reference posture set.")
            else:
                good_frames = 0
                bad_frames += 1
                good_posture_streak = 0 
            
            # --- Draw custom feedback lines over the skeleton (keep lines, no text) ---
            # cv2.line(image, (l_shldr_x, l_shldr_y), (r_shldr_x, r_shldr_y), shoulder_color, 4)
            # cv2.line(image, (shldr_mid_x, shldr_mid_y), (nose_x, nose_y), neck_color, 4)

            # Draw reference point and line if set
            #if reference_set:
                # cv2.circle(image, reference_shldr_mid, 5, yellow, -1)
                # cv2.line(image, (reference_shldr_mid[0], 0), (reference_shldr_mid[0], h), yellow, 1)

            # Calculate posture time
            good_time = (1 / fps) * good_frames if fps > 0 else 0
            bad_time = (1 / fps) * bad_frames if fps > 0 else 0

            # Send warning if bad posture is maintained
            if bad_time > BAD_POSTURE_WARNING_TIME:
                sendWarning(f"Bad posture for {round(bad_time, 1)} seconds!")

            # Display RULA and REBA scores (integrated enhancement)
            # cv2.putText(image, f"RULA Score: {rula_score_val}", (10, h - 50), font, 0.7, blue, 2)
            # cv2.putText(image, f"REBA Score: {reba_score_val}", (10, h - 80), font, 0.7, blue, 2)

            # --- Log Data to CSV ---
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_data = [timestamp, round(fps, 2), good_time, bad_time, rula_score_val, reba_score_val, shoulder_alignment, neck_inclination, tilt_text, "Yes" if is_good_posture else "No"]
            
            # Open in append mode, write one row, and close to force write
            with open(LOG_FILE_PATH, 'a', newline='') as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(log_data)

            # Display the frame
            cv2.imshow('Posture Detection', image)

    else:
        # Reset trackers if no person is detected
        prev_l_wrist_pos = None
        prev_r_wrist_pos = None
        smoothed_landmarks = {}
        # No text

    # Display the resulting frame (no text)
    cv2.imshow('Posture Detection', image)

    # Write the frame into the file 'output.mp4'
    # video_output.write(image)

    # Press 'q' to exit, 'r' to reset reference posture
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        reference_set = False
        good_posture_streak = 0
        reference_shldr_mid = None
        reference_nose_pos = None
        print("Reference posture reset.")

cap.release()
# video_output.release()
cv2.destroyAllWindows()