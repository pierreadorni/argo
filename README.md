# AR Go Scorer

An advanced computer vision system that detects Go boards in images, analyzes stone positions, computes territory using the goscorer library, and overlays the results back onto the original image as an augmented reality view.

## Features

- **Automatic Go Board Detection**: Uses OpenCV to detect Go boards in images with perspective correction
- **Board Size Recognition**: Automatically detects 9×9, 13×13, or 19×19 board sizes
- **Stone Detection**: Identifies black and white stones using computer vision techniques
- **Territory Scoring**: Uses the goscorer library for accurate territory calculation with seki detection
- **AR Visualization**: Overlays territory results back onto the original image with proper perspective
- **Debug Mode**: Comprehensive logging and intermediate visualizations for development

## System Overview

The AR Go Scorer pipeline consists of several stages:

1. **Image Input**: Load the source image containing a Go board
2. **Board Detection**: Find the board boundaries using contour detection
3. **Perspective Correction**: Apply homography to get a top-down view
4. **Board Size Detection**: Analyze grid lines to determine board size (9×9, 13×13, 19×19)
5. **Stone Detection**: Classify each intersection as empty, black stone, or white stone
6. **Territory Scoring**: Use goscorer to compute territory ownership
7. **AR Overlay**: Create semi-transparent territory visualization
8. **Perspective Restoration**: Transform the overlay back to the original viewpoint

## Installation

### Prerequisites

- Python 3.6 or higher
- pip package manager

### Quick Setup

1. Clone or download this repository
2. Run the setup script:

```bash
python setup_ar_scorer.py
```

This will install all required dependencies:
- OpenCV (opencv-python)
- NumPy
- GoScorer (from the local goscorer directory)

### Manual Installation

If you prefer to install dependencies manually:

```bash
pip install opencv-python numpy
pip install -e ./goscorer
```

## Usage

### Basic Usage

```bash
python ar_scorer.py path/to/your/go_board_image.jpg
```

### Save Output

```bash
python ar_scorer.py path/to/your/go_board_image.jpg -o output_image.jpg
```

### Debug Mode

```bash
python ar_scorer.py path/to/your/go_board_image.jpg --debug
```

### Create Test Images

To create synthetic test images for development:

```bash
python create_test_images.py
```

This creates test images in the `test_images/` directory with different board sizes.

## Algorithm Details

### Board Detection

1. **Preprocessing**: Convert to grayscale and apply Gaussian blur
2. **Edge Detection**: Use adaptive thresholding to create binary image
3. **Contour Detection**: Find external contours and filter by area
4. **Shape Analysis**: Look for quadrilateral contours (4 corners)
5. **Corner Ordering**: Sort corners in consistent clockwise order

### Perspective Correction

1. **Homography Calculation**: Compute perspective transformation matrix
2. **Image Warping**: Apply transformation to get top-down view
3. **Size Normalization**: Scale to consistent pixel dimensions

### Board Size Detection

1. **Line Detection**: Use Hough transform to detect grid lines
2. **Line Classification**: Separate horizontal and vertical lines
3. **Line Counting**: Group similar lines and count unique positions
4. **Size Mapping**: Map line counts to standard board sizes (9, 13, 19)

### Stone Detection

1. **Grid Sampling**: Extract regions around each intersection
2. **Feature Extraction**: Calculate intensity statistics and uniformity
3. **Classification**: Use thresholds to classify as empty/black/white
4. **Circular Masking**: Focus analysis on central circular region

### Territory Scoring

1. **GoScorer Integration**: Convert detected stones to goscorer format
2. **Territory Analysis**: Use goscorer's sophisticated algorithms
3. **Seki Detection**: Handle complex life-and-death situations
4. **Result Processing**: Extract territory ownership information

### AR Overlay

1. **Overlay Creation**: Generate semi-transparent territory visualization
2. **Color Coding**: Black territory (black squares), White territory (white squares)
3. **Inverse Transform**: Apply inverse homography to restore perspective
4. **Blending**: Combine with original image using alpha blending

## Configuration

The AR Go Scorer can be customized by modifying parameters in the `ARGoScorer` class:

```python
# Board detection parameters
self.min_board_area = 10000      # Minimum area for board detection
self.approx_epsilon = 0.02       # Contour approximation epsilon

# Stone detection parameters  
self.stone_threshold = 0.3       # Threshold for stone detection
self.min_stone_area = 100        # Minimum area for stone detection
```

## Output Format

The AR Go Scorer provides:

1. **Visual Output**: Original image with territory overlay
2. **Scoring Summary**: Text summary of stones and territory counts
3. **Debug Images** (in debug mode): Intermediate processing steps

### Scoring Summary Example

```
==================================================
SCORING SUMMARY
==================================================
Board size: 19x19
Black stones: 89
White stones: 84
Black territory: 45
White territory: 51
Black total: 134
White total: 135
==================================================
```

## Technical Requirements

### Image Quality

For best results, input images should have:
- Clear view of the entire Go board
- Good contrast between stones and board
- Minimal shadows or reflections
- Board roughly rectangular in the image

### Lighting Conditions

- Avoid extreme shadows or highlights
- Uniform lighting across the board is preferred
- Some perspective distortion is handled automatically

### Board Types

- Works with traditional wooden boards
- Supports various stone colors (black/white contrast required)
- Grid lines should be clearly visible

## Troubleshooting

### Common Issues

1. **Board Not Detected**
   - Ensure the board occupies significant portion of image
   - Check that all four corners are visible
   - Try adjusting `min_board_area` parameter

2. **Wrong Board Size Detected**
   - Verify grid lines are clearly visible
   - Check image quality and contrast
   - Use debug mode to see line detection results

3. **Stone Detection Errors**
   - Ensure good contrast between stones and board
   - Check lighting conditions
   - Adjust stone detection thresholds if needed

4. **Installation Issues**
   - Verify Python version (3.6+ required)
   - Check OpenCV installation: `python -c "import cv2; print(cv2.__version__)"`
   - Ensure goscorer is properly installed

### Debug Mode

Use `--debug` flag to see:
- Detailed logging of each processing step
- Intermediate images showing detection results
- Stone classification details
- Algorithm decision points

## License

This project builds upon the goscorer library by lightvector, released under the MIT License.

## Contributing

Contributions are welcome! Areas for improvement:
- Enhanced stone detection algorithms
- Support for different board materials/colors
- Performance optimizations
- Additional output formats
- Mobile/web deployment

## Acknowledgments

- **goscorer library**: Core territory scoring algorithms by lightvector
- **OpenCV**: Computer vision and image processing
- **NumPy**: Numerical computations
