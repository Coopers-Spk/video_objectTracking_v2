# ---- fix's to do------
# associate deepsort max_age to track_history to fix memory leak.

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import os

class DeepSortTracker:
    def __init__(self, model_path='yolov8l.pt', video_path='test_video_6.mp4'):
        # --- Model & Video Initialization ---
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_path)

        # --- Frame Properties ---
        self.framewidth = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frameheight = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # --- DeepSORT Tracker Initialization ---
        self.tracker = DeepSort(
            max_age=40,
            n_init=5,
            nms_max_overlap=1.0,
            max_cosine_distance=0.48,
            nn_budget=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True,
            polygon=False,
        )

        # --- Video Output Setup ---
        output_folder = 'outputs'
        os.makedirs(output_folder, exist_ok=True)
        self.output_path = os.path.join(output_folder, 'output_video_nseg_debug4.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.framewidth, self.frameheight))

        if not self.out.isOpened():
            print(f"Error: Could not open VideoWriter for path {self.output_path}")
            self.cap.release()
            exit()
        else:
            print(f"VideoWriter successfully opened. Output will be saved to {self.output_path}")

        # --- Tracking & Visuals State ---
        self.track_history = {}
        self.frame_count = 0
        self.id_history = []
        self.tripline_x = int(self.framewidth / 2) + 50
        self.tripline_tracker = 0
        self.tripline_id = []

        self.stationary_ids = set()
        self.not_moved ={}
        self.stationary_threshold = 15  # Max distance in pixels to be considered stationary
        self.stationary_check_frames = 20 # Number of frames to check for movement


        self.colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0),
            (255, 192, 203), (0, 128, 0), (128, 128, 0), (128, 0, 0),
            (255, 20, 147), (0, 191, 255), (255, 140, 0), (75, 0, 130)
        ]

    def process_detections(self, results):
        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    if confidence > 0.5 and class_id == 0: # Only track persons
                        bbox_xywh = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                        detections.append((bbox_xywh, confidence, class_id))
                        self.id_history.append(class_id)
        return detections

    def draw_tracks(self, frame, tracks):
        cv2.line(frame, (self.tripline_x, 0), (self.tripline_x, self.frameheight), (255, 0, 0), 1)

        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = int(track.track_id)

            if track_id in self.stationary_ids:
                continue

            bbox = track.to_ltwh()
            x, y, w, h = map(int, bbox)
            
            class_id = track.get_det_class()
            
            color = self.colors[track_id % len(self.colors)]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            label = f'ID: {track_id}'
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
            buffer = 3
            text_y = max(text_height + buffer, y)
            cv2.rectangle(frame, (x, text_y - text_height - buffer), (x + text_width, text_y + buffer), color, -1)
            cv2.putText(frame, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            
            # Find centre, add centre to history
            center = (x + w // 2, y + h // 2)
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append(center)
            
            if track_id not in self.tripline_id and class_id == 0:
                history = self.track_history[track_id]
                if len(history) >= 2:
                    previous_point = history[-2]
                    current_point = history[-1]
                    if (previous_point[0] < self.tripline_x and current_point[0] >= self.tripline_x) or \
                       (previous_point[0] > self.tripline_x and current_point[0] <= self.tripline_x):
                        self.tripline_tracker += 1
                        self.tripline_id.append(track_id)
            
            if len(self.track_history[track_id]) > 20:
                self.track_history[track_id].pop(0)

            if len(self.track_history[track_id]) > 1:
                points = np.array(self.track_history[track_id], dtype=np.int32)
                cv2.polylines(frame, [points], False, color, 2)

    def cleanup_inactive_tracks(self, tracks):
            """
            Removes inactive tracks from data structures to prevent memory waste.
            """
            active_track_ids = {int(t.track_id) for t in tracks}
            
            history_keys_to_check = list(self.track_history.keys()) 
            for track_id in history_keys_to_check:
                if track_id not in active_track_ids:
                    del self.track_history[track_id]
                    # Also remove from stationary set if present
                    if track_id in self.stationary_ids:
                        self.stationary_ids.remove(track_id)

    def check_for_stationary_objects(self, tracks):

        for track_id in self.track_history:
            if len(self.track_history[track_id]) >= 3:
                x_values = [x[0] for x in self.track_history[track_id][-3:-1][0]]
                moved = abs(self.track_history[track_id][-1][0] - int((sum(x_values)/2)))
                if moved > 3:
                    self.not_moved [track_id] = True
                if moved <= 3:
                    self.track_history[track_id] = False

    def run(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1

            results = self.model(frame, stream=True, verbose=False, save=False)

            detections = self.process_detections(results)

            tracks = self.tracker.update_tracks(detections, frame=frame)

            self.draw_tracks(frame, tracks)

            #self.cleanup_inactive_tracks(tracks)
            #self.check_for_stationary_objects(tracks)

            print(f"{self.frame_count} of {self.total_frames} processed")
            confirmed_tracks = len([t for t in tracks if t.is_confirmed()])
            info_text = f"Frame: {self.frame_count} | Active Tracks: {confirmed_tracks} | Count: {self.tripline_tracker}"
            deepsort_info = f"Total Unique Tracks Created: {len(self.track_history)}"
            cv2.putText(frame, info_text, (10, 45), cv2.FONT_HERSHEY_DUPLEX, 1, (86, 168, 50), 2)
            cv2.putText(frame, deepsort_info, (10, 90), cv2.FONT_HERSHEY_DUPLEX, 1, (86, 168, 50), 1)

            self.out.write(frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        self.out.release()
        print(f"Processing complete. Output video saved to {self.output_path}")

def main():
    # Create an instance of the tracker class
    tracker = DeepSortTracker(model_path='yolov8l.pt', video_path='test_video_6.mp4')
    # Call the run method to start processing
    tracker.run()

if __name__ == "__main__":
    main()
