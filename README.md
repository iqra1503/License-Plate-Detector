# Automatic Number Plate Recognition (ANPR) using YOLOv8

A computer vision project that detects and reads license plates from traffic video in real time.

## Demo
A demo picture is given. 

## How It Works
1. YOLOv8 detects vehicles in each video frame
2. SORT algorithm tracks each vehicle across frames
3. A custom trained YOLOv8 model detects the license plate region
4. OpenCV processes the license plate (grayscale + threshold)
5. EasyOCR reads the license plate text
6. Results are saved to a CSV file
7. Final output video is generated with bounding boxes and plate numbers overlaid

## Technologies Used
- Python
- YOLOv8 (Ultralytics)
- EasyOCR
- OpenCV
- SORT (Simple Online Realtime Tracker)
- Google Colab

## Files
- `main.py` — main detection and tracking logic
- `util.py` — helper functions (OCR, CSV writing, car matching)
- `add_missing_data.py` — interpolates missing frames in CSV
- `visualize.py` — generates the final annotated output video

## How To Run
1. Open Google Colab
2. Install dependencies: `pip install ultralytics easyocr filterpy`
3. Clone SORT: `git clone https://github.com/abewley/sort`
4. Upload your video and license plate detector model
5. Run `main.py` → `add_missing_data.py` → `visualize.py`

## Credits
Built by following the tutorial by [ComputerVisionEngineer](https://www.youtube.com/watch?v=fyJB1t0o0ms) on YouTube.
