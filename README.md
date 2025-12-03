# plant_health-detector
# Plant Health Detector

A color-based plant health analysis system using digital image processing techniques.

## Project Overview

This project analyzes plant leaf images to determine health based on color distribution. It uses HSV color space segmentation and morphological operations to identify healthy (green) and unhealthy (yellow/brown) regions, then calculates a quantitative health score.

**Authors:** Aarushi Sinha & Siri Rao  
**Course:** Digital Image Processing

## Features

- RGB to HSV color space conversion for robust color detection
- Automatic leaf segmentation from background
- Healthy/unhealthy region classification using color thresholding
- Morphological operations for noise removal
- Green Health Index (GHI) calculation
- Visual output with colored overlays
- Batch processing for multiple images
- Detailed analysis figures for documentation

## Installation

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/plant-health-detector.git
cd plant-health-detector
```

2. Create and activate virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Single Image Analysis
```bash
cd src
python plant_health_detector.py ../images/leaf1.jpg
```

### Batch Processing
Place images in the `images/` folder, then:
```bash
cd src
python batch_processor.py
```

### Detailed Analysis (for report figures)
```bash
cd src
python batch_processor.py --detailed ../images/leaf1.jpg
```

## Output

- Analyzed images with colored overlays saved to `output/`
- Health report CSV with statistics
- Comparison figures for multiple images

## Methods

Based on techniques from Gonzalez & Woods, *Digital Image Processing* (4th Edition):

1. **Preprocessing:** Gaussian blur for noise reduction
2. **Color Space Conversion:** BGR to HSV
3. **Segmentation:** HSV thresholding for color classification
4. **Morphological Operations:** Opening and closing for mask refinement
5. **Health Calculation:** Green Health Index = (healthy pixels / total pixels) × 100

## References

[1] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.