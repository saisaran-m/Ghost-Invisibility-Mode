import cv2
import numpy as np

# Try importing mediapipe and track if it's available
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

class SelfieSegmenter:
    """
    Wrapper for MediaPipe Selfie Segmentation.
    Gracefully handles absence of mediapipe.
    """
    def __init__(self, model_selection=0):
        self.available = MEDIAPIPE_AVAILABLE
        self.model = None
        if self.available:
            try:
                self.mp_selfie = mp.solutions.selfie_segmentation
                self.model = self.mp_selfie.SelfieSegmentation(model_selection=model_selection)
            except Exception as e:
                print(f"Error initializing MediaPipe Selfie Segmentation: {e}")
                self.available = False

    def get_mask(self, frame):
        """
        Generates a segmentation mask for the person.
        Returns a float32 mask in range [0, 1] where 1 represents the person.
        Returns None if MediaPipe is unavailable or fails.
        """
        if not self.available or self.model is None:
            return None
        
        try:
            # Convert BGR frame to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model.process(rgb_frame)
            
            if results.segmentation_mask is not None:
                return results.segmentation_mask
        except Exception as e:
            print(f"Error processing frame in MediaPipe: {e}")
        
        return None

class HandGestureController:
    """
    Wrapper for MediaPipe Hands.
    Detects gestures like Thumbs Up, Fist, Finger Count, and Pinch Distance.
    """
    def __init__(self):
        self.available = MEDIAPIPE_AVAILABLE
        self.model = None
        if self.available:
            try:
                self.mp_hands = mp.solutions.hands
                self.mp_drawing = mp.solutions.drawing_utils
                self.model = self.mp_hands.Hands(
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.7
                )
            except Exception as e:
                print(f"Error initializing MediaPipe Hands: {e}")
                self.available = False

    def process_frame(self, frame):
        """
        Processes frame for hands.
        Returns:
            hand_landmarks: MediaPipe hand landmarks object.
            gesture: string name of the detected gesture (None, 'Thumbs Up', 'Fist', 'Pinch', or finger count '1'-'5').
            pinch_value: float ratio in range [0.0, 1.0] representing pinch width.
        """
        if not self.available or self.model is None:
            return None, None, 1.0

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                # We only track the first hand found
                landmarks = results.multi_hand_landmarks[0]
                gesture, pinch_value = self.classify_hand(landmarks)
                return landmarks, gesture, pinch_value
        except Exception as e:
            print(f"Error in hand processing: {e}")
            
        return None, None, 1.0

    def draw_landmarks(self, frame, hand_landmarks):
        """Draws skeletal hand connections onto the frame."""
        if not self.available or hand_landmarks is None:
            return frame
            
        out_frame = frame.copy()
        self.mp_drawing.draw_landmarks(
            out_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=(181, 173, 0), thickness=2, circle_radius=2), # Cyan lines
            self.mp_drawing.DrawingSpec(color=(99, 46, 255), thickness=2, circle_radius=2)   # Pink dots
        )
        return out_frame

    def classify_hand(self, landmarks):
        """
        Classifies the shape of the hand landmarks.
        Returns (gesture_name, pinch_ratio).
        """
        l = landmarks.landmark
        
        # Helper function to compute distance between two landmarks
        def get_dist(idx1, idx2):
            return np.sqrt((l[idx1].x - l[idx2].x)**2 + (l[idx1].y - l[idx2].y)**2 + (l[idx1].z - l[idx2].z)**2)

        # 1. Compute Hand Scale factor (distance from wrist (0) to middle knuckle (9))
        hand_scale = get_dist(0, 9)
        if hand_scale < 0.001:
            hand_scale = 0.1

        # 2. Check individual finger folding states
        # A finger is folded if its tip is closer to the wrist than the knuckle joint
        # Tip landmarks: Index 8, Middle 12, Ring 16, Pinky 20
        # Knuckle/Pip landmarks: Index 6, Middle 10, Ring 14, Pinky 18
        index_up = l[8].y < l[6].y
        middle_up = l[12].y < l[10].y
        ring_up = l[16].y < l[14].y
        pinky_up = l[20].y < l[18].y
        
        # Thumb moves sideways, so we check vertical coordinates or horizontal distance
        # Thumb tip (4) is up if it is higher than thumb joint (3)
        thumb_up = l[4].y < l[3].y

        # Count raised fingers (excluding thumb for simple count)
        fingers_up_count = sum([index_up, middle_up, ring_up, pinky_up])

        # 3. Check Thumbs Up gesture:
        # Only the thumb is raised, and it is higher than the rest of the hand.
        # Other fingers are closed (folded).
        # We also verify the thumb is pointing upwards (tip.y < joint.y)
        is_thumbs_up = thumb_up and not index_up and not middle_up and not ring_up and not pinky_up
        if is_thumbs_up:
            return "Thumbs Up", 1.0

        # 4. Check Fist gesture:
        # All fingers are folded, including thumb
        is_fist = not thumb_up and not index_up and not middle_up and not ring_up and not pinky_up
        if is_fist:
            return "Fist", 0.0

        # 5. Check Pinch gesture:
        # Distance between thumb tip (4) and index tip (8).
        pinch_dist = get_dist(4, 8)
        pinch_ratio = pinch_dist / hand_scale
        
        # Normalize pinch ratio to [0.0, 1.0] transparency range:
        # Closed pinch (distance < 0.25 hand size) -> alpha = 0.0
        # Extended index (distance > 0.85 hand size) -> alpha = 1.0
        alpha_val = np.clip((pinch_ratio - 0.2) / 0.65, 0.0, 1.0)
        
        # If index and thumb are close but other fingers are extended:
        # Treat as a Pinch gesture instead of general count
        if pinch_ratio < 0.35 and (middle_up or ring_up or pinky_up):
            return "Pinch", alpha_val

        # 6. Tab switches (Fingers count)
        total_fingers = sum([thumb_up, index_up, middle_up, ring_up, pinky_up])
        if total_fingers == 1:
            return "1 Finger", alpha_val
        elif total_fingers == 2:
            return "2 Fingers", alpha_val
        elif total_fingers == 3:
            return "3 Fingers", alpha_val
        elif total_fingers == 4:
            return "4 Fingers", alpha_val
        elif total_fingers == 5:
            return "5 Fingers (Palm)", alpha_val

        return None, 1.0

class GhostEffectEngine:
    def __init__(self):
        self.accumulator = None
        self.frozen_person = None
        self.frozen_mask = None

    def capture_freeze(self, frame, mask):
        """
        Saves a copy of the current segmented person to overlay later.
        mask is a float32 mask in range [0, 1] representing the person.
        """
        if mask is None:
            # If no mask (e.g. AI not available), use a dummy center mask
            h, w = frame.shape[:2]
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.circle(mask, (w // 2, h // 2), min(h, w) // 3, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (51, 51), 0)

        # Ensure mask shape matches frame (2D float mask)
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        
        # Save a copy of the person
        self.frozen_mask = mask.copy()
        
        # Keep only the person pixels, black out the background
        mask_3d = np.expand_dims(mask, axis=2)
        self.frozen_person = (frame * mask_3d).astype(np.uint8)

    def clear_freeze(self):
        self.frozen_person = None
        self.frozen_mask = None

    def apply_color_cloak(self, frame, background, hsv_lower, hsv_upper, alpha=0.0):
        """
        Classic Invisibility Cloak based on HSV color range.
        If alpha > 0, make the cloak semi-transparent (ghostly).
        """
        if background is None:
            return frame, None

        # Convert frame to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Threshold to get mask for the chosen color
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
        
        # Clean mask with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # Soften edges of the mask
        mask_blurred = cv2.GaussianBlur(mask, (15, 15), 0)
        mask_float = mask_blurred.astype(np.float32) / 255.0
        mask_3d = np.expand_dims(mask_float, axis=2)
        
        # Blend: replacement = background * mask_3d + frame * (1 - mask_3d)
        effective_mask = mask_3d * (1.0 - alpha)
        
        output = (background * effective_mask + frame * (1.0 - effective_mask)).astype(np.uint8)
        return output, mask

    def apply_ai_invisibility(self, frame, background, segmenter, threshold=0.1, alpha=0.0):
        """
        Uses MediaPipe segmenter to replace the person with the background.
        alpha controls transparency (0.0 = completely invisible, 0.5 = transparent ghost, 1.0 = normal).
        """
        if background is None:
            return frame, None

        mask = segmenter.get_mask(frame)
        if mask is None:
            # Fallback to no effect if segmenter fails/is missing
            return frame, None

        # Soften mask edges
        mask_blurred = cv2.GaussianBlur(mask, (21, 21), 0)
        
        # If mask value > threshold, treat as person. We apply a threshold map
        # to ensure strong segmentation edges, but keep smoothness.
        mask_soft = np.clip((mask_blurred - threshold) / (1.0 - threshold), 0.0, 1.0)
        mask_3d = np.expand_dims(mask_soft, axis=2)

        # Blend
        bg_blend = mask_3d * (1.0 - alpha)
        output = (background * bg_blend + frame * (1.0 - bg_blend)).astype(np.uint8)
        
        return output, mask_soft

    def apply_ghost_trail(self, frame, decay_rate=0.2):
        """
        Applies a temporal frame accumulation to create a motion-blur trail.
        decay_rate: float in range (0.0, 1.0]. Lower values mean longer ghost trails.
        """
        if self.accumulator is None or self.accumulator.shape != frame.shape:
            self.accumulator = frame.astype(np.float32)
            return frame

        # cv2.accumulateWeighted: accumulator = (1 - decay_rate) * accumulator + decay_rate * frame
        cv2.accumulateWeighted(frame, self.accumulator, decay_rate)
        return cv2.convertScaleAbs(self.accumulator)

    def apply_time_freeze(self, frame, alpha=0.5):
        """
        Overlays the saved frozen person onto the live camera stream.
        alpha: transparency of the frozen clone.
        """
        if self.frozen_person is None or self.frozen_mask is None:
            return frame

        # Ensure dimensions match (in case resolution changed)
        if self.frozen_person.shape[:2] != frame.shape[:2]:
            self.frozen_person = cv2.resize(self.frozen_person, (frame.shape[1], frame.shape[0]))
            self.frozen_mask = cv2.resize(self.frozen_mask, (frame.shape[1], frame.shape[0]))

        mask_3d = np.expand_dims(self.frozen_mask * alpha, axis=2)
        
        # Blend frozen person on top of the live frame
        output = (frame * (1.0 - mask_3d) + self.frozen_person * mask_3d).astype(np.uint8)
        return output

    def apply_background_subtraction_invisibility(self, frame, background, threshold_val=25, alpha=0.0):
        """
        Fallback invisibility using simple BGR background subtraction.
        Detects differences between live frame and static background.
        """
        if background is None:
            return frame, None

        # Absolute difference between current frame and background
        diff = cv2.absdiff(frame, background)
        # Convert to grayscale
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        # Threshold to create binary mask of difference (moving objects / person)
        _, mask = cv2.threshold(gray_diff, threshold_val, 255, cv2.THRESH_BINARY)
        
        # Clean mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # Soften edges
        mask_blurred = cv2.GaussianBlur(mask, (21, 21), 0)
        mask_float = mask_blurred.astype(np.float32) / 255.0
        mask_3d = np.expand_dims(mask_float, axis=2)

        # Blend: replace difference (person) with background
        bg_blend = mask_3d * (1.0 - alpha)
        output = (background * bg_blend + frame * (1.0 - bg_blend)).astype(np.uint8)
        
        return output, mask_float
