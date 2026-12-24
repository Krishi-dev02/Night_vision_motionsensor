# Night Vision Motion Sensor

An accurate OpenCV motion detector with a night-vision look: MOG2 background subtraction, shadow/noise rejection, a green night-vision tint, and audible alerts when motion is detected.

## Features

- **MOG2 background subtraction** for reliable motion detection
- Ignores shadows and camera noise (fewer false alarms)
- Night-vision style tinted feed
- Audible beep alert on motion (macOS / Linux)

## Requirements

- Python 3
- A webcam
- OpenCV and NumPy

## Run it

```bash
pip install opencv-python numpy
python nght_vsn.py
```

### Sound on Linux / macOS

The alert beep uses `playsound` on Linux/macOS:

```bash
pip install playsound
# place a beep.wav file next to nght_vsn.py
```

```python
from playsound import playsound

def beep():
    playsound("beep.wav")
```

## How it works

Each webcam frame is fed through OpenCV's MOG2 background subtractor, which models the static scene and flags pixels that move. Shadow detection and morphological cleanup remove noise, contours above a size threshold trigger the alert, and the frame is tinted green for the night-vision effect.

## Author

Built by [Krishi](https://github.com/Krishi-dev02).

## Educational use

A learning project for OpenCV motion detection. Point the camera only at spaces you own or have permission to monitor.
