# Tapo Camera Object Tracking with DeepSORT

Real-time object tracking system using YOLOv8 for detection and DeepSORT for multi-object tracking. Optimized for Tapo IP cameras with RTSP streaming.

## Features

- **Real-time object detection** using YOLOv8
- **Multi-object tracking** with DeepSORT (appearance-based tracking)
- **Stationary object filtering** - excludes non-moving objects after 5 frames
- **Tripline counting** - counts objects crossing a vertical line
- **Trajectory visualization** - shows object movement paths
- **RTSP camera support** - works with Tapo and other IP cameras
- **Secure credential management** - uses `.env` for sensitive data

## System Requirements

### Hardware
- **Minimum**: 4GB RAM, dual-core CPU
- **Recommended**: 8GB+ RAM, GPU with CUDA support
- **Camera**: RTSP-compatible IP camera (Tapo C200/C210 tested)

### Software
- Python 3.8 or higher (3.10+ recommended)
- pip (Python package manager)
- (Optional) CUDA-compatible GPU for faster processing

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Coopers-Spk/tapo_Objtracking_DeepSort_v2.git
cd tapo_Objtracking_DeepSort_v2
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
model = YOLO('yolov8m.pt')  # or yolov8s.pt for faster, less accurate
```

### 5. Configure Camera Credentials
```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your camera RTSP URL
# Example for Tapo camera:
RTSP_URL=rtsp://username:password@192.168.1.100:554/stream2
```

**Finding your Tapo RTSP URL:**
- Username: Camera username (set in Tapo app)
- Password: Camera password
- IP: Camera IP address (found in Tapo app > Device Settings)
- Stream: `stream1` (high quality, needs GPU) or `stream2` (lower quality, CPU-friendly)

## Usage

### Run the Tracker
```bash
python tapo_feed_objtracking_deepSort.py
```

### Controls
- **Press 'q'** to quit the application
- Video window shows real-time tracking with:
  - Colored bounding boxes around objects
  - Track IDs for each object
  - Trajectory lines showing movement paths
  - Tripline (blue vertical line) for counting
  - Statistics (frame count, active tracks, tripline count)

### Configuration Options

Edit the script's `main()` function to adjust:

```python
MODEL_PATH = 'yolov8m.pt'  # Options: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt
```

**Model Trade-offs:**
- `yolov8n.pt`: Fastest, least accurate (7MB)
- `yolov8s.pt`: Balanced speed/accuracy (22MB)
- `yolov8m.pt`: Better accuracy, slower (52MB)
- `yolov8l.pt`: High accuracy, needs GPU (87MB)

### DeepSORT Parameters

In `DeepSortTracker.__init__()`:

```python
max_age=25              # Frames before deleting lost track
n_init=5                # Frames before confirming new track
max_cosine_distance=0.4 # Appearance similarity threshold (0.2-0.5)
embedder="mobilenet"    # Appearance feature extractor
```

### Stationary Object Filtering

In `still_objects()` method:

```python
if len(self.track_history[track_id]) >= 10:  # Frames to check (5-20)
    moved = abs(...)
    if moved < 10:  # Pixel threshold (5-20)
        self.is_stationary[track_id] = True
```

**Adjust these values if:**
- Too many objects disappear → Increase threshold (10 → 20)
- Stationary objects still show → Decrease threshold (10 → 5)

## Project Structure

```
tapo_Objtracking_DeepSort_v2/
├── tapo_feed_objtracking_deepSort.py  # Main tracking script
├── video_objectTracking_v1.py         # Video file version
├── video_objTracking_v2.py            # Video with output saving
├── .env                               # Your camera credentials (DO NOT COMMIT)
├── .env.example                       # Template for credentials
├── .gitignore                         # Protects sensitive files
├── README.md                          # This file
├── yolov8m.pt                         # YOLO model (auto-downloaded)
├── yolov8s.pt                         # Alternative YOLO model
├── osnet_x0_25_market1501.pth        # DeepSORT appearance model
├── test_data/                         # Test videos
├── outputs/                           # Saved output videos
└── projects/                          # Archived experimental scripts
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'cv2'"
```bash
pip install opencv-python
```

### "ModuleNotFoundError: No module named 'dotenv'"
```bash
pip install python-dotenv
```

### "ERROR: RTSP_URL not found in .env file!"
Create `.env` file with your camera URL:
```bash
cp .env.example .env
# Edit .env with your credentials
```

### Camera Connection Issues
- Check camera IP address is correct
- Verify username/password in Tapo app
- Ensure camera is on same network
- Try `stream2` instead of `stream1` (lower quality, more reliable)
- Check firewall isn't blocking port 554

### Performance Issues (Low FPS)
- Use smaller YOLO model: `yolov8s.pt` or `yolov8n.pt`
- Use `stream2` instead of `stream1`
- Reduce frame resolution in camera settings
- Use GPU if available
- Close other applications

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

1. **Video Capture**: Connects to RTSP camera stream
2. **Detection**: YOLOv8 detects objects in each frame
3. **Tracking**: DeepSORT assigns consistent IDs across frames using:
   - Kalman filter (motion prediction)
   - MobileNet embedder (appearance matching)
4. **Stationary Filtering**: Removes objects that haven't moved significantly
5. **Visualization**: Draws boxes, IDs, trajectories, and statistics
6. **Tripline Counting**: Counts objects crossing vertical line

## Dataset Information

YOLOv8 is trained on the COCO dataset with 80 object classes:
- person, bicycle, car, motorcycle, airplane, bus, train, truck, boat
- traffic light, fire hydrant, stop sign, parking meter, bench
- bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
- [Full list](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)

## Credits & References

- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **DeepSORT**: [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
- **COCO Dataset**: [cocodataset.org](https://cocodataset.org/)
- **OpenCV**: [opencv.org](https://opencv.org/)

## License

This project uses pre-trained models with their respective licenses:
- YOLOv8: AGPL-3.0
- DeepSORT: GNU GPL

## Contributing

Issues and pull requests welcome! Please ensure:
- Test your changes locally
- Don't commit `.env` files or credentials
- Follow existing code style

## Support

For issues or questions:
- Open an issue on GitHub
- Check existing issues for solutions
- Include error messages and system info

---

**Note**: Keep your `.env` file secure and never commit it to version control. The `.gitignore` file is configured to protect it.
