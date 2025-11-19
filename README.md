# Video Object Tracking with DeepSORT v2

Object tracking system for video files using YOLOv8 for detection and DeepSORT for multi-object tracking. Processes video files with trajectory visualization, tripline counting, and outputs processed videos.

## Features

- **Object detection** using YOLOv8 (person class tracking)
- **Multi-object tracking** with DeepSORT (appearance-based tracking with MobileNet embedder)
- **Person-only tracking** - filters to track only human subjects (class_id == 0)
- **Tripline counting** - counts people crossing a vertical line
- **Trajectory visualization** - displays 20-frame movement history for each tracked person
- **Color-coded tracks** - unique colors for each tracked ID
- **Video output** - saves processed video with tracking overlays to outputs folder
- **Memory management** - automatic cleanup of inactive tracks (commented, ready to enable)
- **Stationary object detection** - framework for filtering non-moving objects (in development)

## System Requirements

### Hardware
- **Minimum**: 4GB RAM, dual-core CPU
- **Recommended**: 8GB+ RAM, GPU with CUDA support for faster processing
- **Storage**: ~500MB for models and dependencies

### Software
- Python 3.8 or higher (3.10+ recommended)
- pip (Python package manager)
- (Optional) CUDA-compatible GPU for significantly faster processing

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Coopers-Spk/video_objectTracking_v2.git
cd video_objectTracking_v2
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install opencv-python
pip install ultralytics
pip install deep-sort-realtime
pip install python-dotenv
pip install numpy
pip install torch torchvision  # For GPU: see PyTorch website for CUDA version
```

**For GPU support**: Visit [PyTorch Get Started](https://pytorch.org/get-started/locally/) to install the correct CUDA version.

### 4. Download YOLO Model
The YOLOv8 model will download automatically on first run. You can also download manually:
```bash
# From Python:
from ultralytics import YOLO
model = YOLO('yolov8l.pt')  # Default model used in script
```

### 5. Prepare Your Video File
Place your video file in the project directory or specify the full path. Supported formats:
- MP4 (recommended)
- AVI
- MOV
- Any format supported by OpenCV

## Usage

### Run the Tracker

Edit the `main()` function in [video_objTracking_v2.py](video_objTracking_v2.py) to set your video file:

```python
def main():
    tracker = DeepSortTracker(model_path='yolov8l.pt', video_path='test_video_6.mp4')
    tracker.run()
```

Then run:
```bash
python video_objTracking_v2.py
```

### Output
- Processed video saved to: `outputs/output_video_nseg_debug4.mp4`
- Console displays: Frame count progress (e.g., "142 of 500 processed")
- Video includes:
  - Colored bounding boxes around tracked people
  - Unique ID labels for each person
  - Trajectory lines showing 20-frame movement history
  - Blue vertical tripline at center of frame
  - On-screen statistics (frame count, active tracks, tripline crossings)

### Configuration Options

Edit the `main()` function or `DeepSortTracker.__init__()` to adjust:

```python
# In main():
model_path='yolov8l.pt'  # YOLO model to use
video_path='your_video.mp4'  # Input video file

# In DeepSortTracker.__init__():
self.output_path = os.path.join(output_folder, 'output_video_nseg_debug4.mp4')  # Output filename
```

**YOLO Model Trade-offs:**
- `yolov8n.pt`: Fastest, least accurate (7MB)
- `yolov8s.pt`: Balanced speed/accuracy (22MB)
- `yolov8m.pt`: Better accuracy, slower (52MB)
- `yolov8l.pt`: High accuracy, needs GPU (87MB) - Default

### DeepSORT Parameters

In `DeepSortTracker.__init__()`:

```python
max_age=40                   # Frames before deleting lost track
n_init=5                     # Frames before confirming new track
max_cosine_distance=0.48     # Appearance similarity threshold (0.2-0.5)
embedder="mobilenet"         # Appearance feature extractor
embedder_gpu=True            # Use GPU for appearance embedding
half=True                    # Use FP16 precision for speed
```

**Tuning Guide:**
- `max_age`: Higher = tracks persist longer when occluded (30-50)
- `n_init`: Lower = faster track initialization (3-7)
- `max_cosine_distance`: Lower = stricter appearance matching (0.3-0.6)

### Tripline Configuration

```python
self.tripline_x = int(self.framewidth / 2) + 50  # Horizontal position of tripline
```

Adjust the offset (+50) to move the tripline left or right.

### Trajectory History Length

```python
if len(self.track_history[track_id]) > 20:  # Keep last 20 points
    self.track_history[track_id].pop(0)
```

Change `20` to adjust trail length (10-50 frames recommended).

## Project Structure

```
video_objectTracking_v2/
├── video_objTracking_v2.py            # Main tracking script with output saving
├── README.md                          # This file
├── yolov8l.pt                         # YOLO model (auto-downloaded)
├── outputs/                           # Saved output videos (auto-created)
│   └── output_video_nseg_debug4.mp4  # Processed video output
└── your_video.mp4                     # Your input video file
```

**Key Files:**
- [video_objTracking_v2.py](video_objTracking_v2.py) - Main script with DeepSortTracker class
- `outputs/` - Folder for processed videos (created automatically)
- `.pt` files - YOLO model weights (downloaded on first run)

## Troubleshooting

### "ModuleNotFoundError: No module named 'cv2'"
```bash
pip install opencv-python
```

### "ModuleNotFoundError: No module named 'deep_sort_realtime'"
```bash
pip install deep-sort-realtime
```

### "FileNotFoundError: [Errno 2] No such file or directory"
Check that your video file path is correct in the `main()` function:
```python
tracker = DeepSortTracker(model_path='yolov8l.pt', video_path='test_video_6.mp4')
```
Use absolute path if the file is in a different directory.

### "Error: Could not open VideoWriter"
The output folder may not exist or codec issues:
- Ensure `outputs/` folder is writable
- Try changing codec: `fourcc = cv2.VideoWriter_fourcc(*'XVID')`
- On Windows, `mp4v` codec should work fine

### Performance Issues (Slow Processing)
- Use smaller YOLO model: `yolov8n.pt` or `yolov8s.pt` instead of `yolov8l.pt`
- Reduce input video resolution (resize video before processing)
- Enable GPU support (see below)
- Close other applications
- Disable trajectory visualization (comment out lines 134-135 in [video_objTracking_v2.py:134-135](video_objTracking_v2.py#L134-L135))

### GPU Not Being Used
Check PyTorch CUDA installation:
```python
import torch
print(torch.cuda.is_available())  # Should print True
```

If False, reinstall PyTorch with CUDA:
```bash
pip uninstall torch torchvision
# Visit pytorch.org for correct CUDA version
```

## How It Works

1. **Video Input**: Reads video file frame by frame using OpenCV
2. **Detection**: YOLOv8 detects persons (class_id=0) in each frame with confidence > 0.5
3. **Tracking**: DeepSORT assigns consistent IDs across frames using:
   - Kalman filter (motion prediction)
   - MobileNet embedder (appearance matching with GPU acceleration)
   - Track confirmation after 5 consecutive frames
4. **Trajectory Tracking**: Records last 20 positions for each tracked person
5. **Tripline Counting**: Detects when tracked persons cross the vertical tripline
6. **Visualization**: Draws boxes, IDs, trajectories, and statistics on each frame
7. **Video Output**: Saves processed frames to MP4 file in `outputs/` folder

**Processing Flow:**
```
Video Frame → YOLOv8 Detection → DeepSORT Tracking →
Draw Overlays → Save Frame → Next Frame
```

## Dataset Information

YOLOv8 is trained on the COCO dataset with 80 object classes. This script specifically tracks:
- **person** (class_id = 0) - Human detection and tracking only

Other detectable classes include:
- bicycle, car, motorcycle, airplane, bus, train, truck, boat
- traffic light, fire hydrant, stop sign, parking meter, bench
- bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
- [Full COCO class list](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)

To track other objects, modify line 80 in [video_objTracking_v2.py:80](video_objTracking_v2.py#L80):
```python
if confidence > 0.5 and class_id == 0:  # Change 0 to desired class_id
```

## Credits & References

- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **DeepSORT**: [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
- **COCO Dataset**: [cocodataset.org](https://cocodataset.org/)
- **OpenCV**: [opencv.org](https://opencv.org/)

## License

This project uses pre-trained models with their respective licenses:
- YOLOv8: AGPL-3.0
- DeepSORT: GNU GPL

## Known Issues & TODO

From [video_objTracking_v2.py:1-2](video_objTracking_v2.py#L1-L2):
- **Memory leak**: Need to associate DeepSORT `max_age` with `track_history` cleanup
- **Stationary object detection**: Framework exists but needs refinement (lines 151-161)
- **Inactive track cleanup**: Implemented but currently commented out (line 178)

## Contributing

Issues and pull requests welcome! Please ensure:
- Test your changes with sample videos
- Follow existing code style
- Document any parameter changes

## Support

For issues or questions:
- Open an issue on GitHub
- Check existing issues for solutions
- Include error messages, system info, and sample video details
