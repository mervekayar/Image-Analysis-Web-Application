# VisionLab

VisionLab is an interactive computer vision and image analysis web application built with Python, OpenCV and Streamlit.

## Features

- Image upload (JPG, JPEG, PNG)
- Image information (width, height, channels and pixel count)
- Smoothing: Gaussian Blur, Median Blur and Bilateral Filter
- Sharpening and contrast enhancement
- Thresholding: Binary, Adaptive and Otsu
- RGB and grayscale histograms
- RGB channel separation
- Edge detection: Canny and Sobel
- Contour detection
- Morphological operations
- Segmentation: K-Means, GrabCut and Watershed
- Original/processed image comparison
- Download processed images as PNG

## Run locally

1. Install Python.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   streamlit run main.py
   ```

## Deployment

This project can be deployed using Streamlit Community Cloud. Connect the GitHub repository, select `main.py` as the app entry point, and deploy.

## Technologies

- Python
- Streamlit
- OpenCV
- NumPy
- Matplotlib
- Pillow
