import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="VisionLab | Image Analysis",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #f5f7fb;
    }
    [data-testid="stSidebar"] {
        background: #eef2f8;
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 750;
        letter-spacing: -1px;
        color: #17243b;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 1.4rem;
    }
    .section-label {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4e9f2;
        padding: 14px 16px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# IMAGE PROCESSING FUNCTIONS
# ---------------------------------------------------------
def to_gray(rgb_image):
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)


def create_histogram(image, grayscale=False):
    fig, ax = plt.subplots(figsize=(9, 4))
    if grayscale:
        gray = to_gray(image)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        ax.plot(hist, color="#334155", label="Grayscale")
        ax.set_title("Grayscale Histogram")
    else:
        for index, color in enumerate(("red", "green", "blue")):
            hist = cv2.calcHist([image], [index], None, [256], [0, 256])
            ax.plot(hist, color=color, label=color.upper())
        ax.set_title("RGB Histogram")

    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Pixel Count")
    ax.set_xlim([0, 256])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def process_image(image, method, options):
    """Return a processed image and optional information."""
    gray = None
    info = {}

    if method == "Original Image":
        return image.copy(), info

    if method == "Gaussian Blur":
        k = options["kernel"]
        return cv2.GaussianBlur(image, (k, k), 0), info

    if method == "Median Blur":
        return cv2.medianBlur(image, options["kernel"]), info

    if method == "Bilateral Filter":
        return cv2.bilateralFilter(
            image,
            options["diameter"],
            options["sigma_color"],
            options["sigma_space"],
        ), info

    if method == "Sharpening":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(image, -1, kernel), info

    if method == "Binary Threshold":
        gray = to_gray(image)
        _, result = cv2.threshold(
            gray, options["threshold"], 255, cv2.THRESH_BINARY
        )
        return result, info

    if method == "Adaptive Threshold":
        gray = to_gray(image)
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            options["block_size"],
            options["constant"],
        ), info

    if method == "Otsu Threshold":
        gray = to_gray(image)
        threshold, result = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        info["Calculated threshold"] = f"{threshold:.2f}"
        return result, info

    if method == "RGB Histogram":
        return None, {"histogram": "rgb"}

    if method == "Grayscale Histogram":
        return None, {"histogram": "grayscale"}

    if method == "Histogram Equalization":
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        equalized = cv2.equalizeHist(y)
        merged = cv2.merge([equalized, cr, cb])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB), info

    if method == "CLAHE":
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(
            clipLimit=options["clip_limit"],
            tileGridSize=(options["tile_size"], options["tile_size"]),
        )
        enhanced = clahe.apply(y)
        merged = cv2.merge([enhanced, cr, cb])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB), info

    if method == "RGB Channel Separation":
        return None, {
            "channels": [
                image[:, :, 0],
                image[:, :, 1],
                image[:, :, 2],
            ]
        }

    if method == "Canny Edge Detection":
        if options["lower"] >= options["upper"]:
            raise ValueError("Lower Threshold must be smaller than Upper Threshold.")
        return cv2.Canny(to_gray(image), options["lower"], options["upper"]), info

    if method == "Sobel Edge Detection":
        gray = to_gray(image)
        k = options["kernel"]
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        direction = options["direction"]
        if direction == "X":
            result = cv2.convertScaleAbs(sobel_x)
        elif direction == "Y":
            result = cv2.convertScaleAbs(sobel_y)
        else:
            result = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
        return result, info

    if method == "Contour Detection":
        gray = to_gray(image)
        _, binary = cv2.threshold(
            gray, options["threshold"], 255, cv2.THRESH_BINARY
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        result = image.copy()
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
        info["Detected contours"] = str(len(contours))
        return result, info

    if method == "Morphological Operations":
        gray = to_gray(image)
        shape_map = {
            "Rectangle": cv2.MORPH_RECT,
            "Ellipse": cv2.MORPH_ELLIPSE,
            "Cross": cv2.MORPH_CROSS,
        }
        kernel = cv2.getStructuringElement(
            shape_map[options["kernel_shape"]],
            (options["kernel_size"], options["kernel_size"]),
        )
        _, binary = cv2.threshold(
            gray, options["threshold"], 255, cv2.THRESH_BINARY
        )
        operation_map = {
            "Erosion": cv2.MORPH_ERODE,
            "Dilation": cv2.MORPH_DILATE,
            "Opening": cv2.MORPH_OPEN,
            "Closing": cv2.MORPH_CLOSE,
            "Morphological Gradient": cv2.MORPH_GRADIENT,
        }
        operation = operation_map[options["operation"]]
        if options["operation"] == "Erosion":
            result = cv2.erode(binary, kernel, iterations=options["iterations"])
        elif options["operation"] == "Dilation":
            result = cv2.dilate(binary, kernel, iterations=options["iterations"])
        else:
            result = cv2.morphologyEx(
                binary, operation, kernel, iterations=options["iterations"]
            )
        return result, info

    if method == "K-Means Segmentation":
        k = options["clusters"]
        height, width = image.shape[:2]
        scale = min(1.0, 600 / max(height, width))
        small = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        pixels = np.float32(small.reshape((-1, 3)))
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2,
        )
        cv2.setRNGSeed(42)
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        segmented = np.uint8(centers)[labels.flatten()].reshape(small.shape)
        result = cv2.resize(
            segmented, (width, height), interpolation=cv2.INTER_NEAREST
        )
        info["Number of clusters"] = str(k)
        return result, info

    if method == "GrabCut Segmentation":
        height, width = image.shape[:2]
        if height < 3 or width < 3:
            raise ValueError("Image is too small for GrabCut.")
        margin = options["margin"] / 100
        x, y = int(width * margin), int(height * margin)
        rect = (x, y, max(1, width - 2 * x), max(1, height - 2 * y))
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mask = np.zeros((height, width), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(
            bgr,
            mask,
            rect,
            bgd_model,
            fgd_model,
            options["iterations"],
            cv2.GC_INIT_WITH_RECT,
        )
        foreground_mask = np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        result = cv2.bitwise_and(image, image, mask=foreground_mask)
        info["mask"] = foreground_mask
        return result, info

    if method == "Watershed Segmentation":
        gray = to_gray(image)
        threshold_type = (
            cv2.THRESH_BINARY
            if options["foreground"] == "Bright Objects"
            else cv2.THRESH_BINARY_INV
        )
        _, binary = cv2.threshold(
            gray, 0, 255, threshold_type + cv2.THRESH_OTSU
        )
        kernel = np.ones(
            (options["kernel_size"], options["kernel_size"]), np.uint8
        )
        opening = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel, iterations=2
        )
        sure_background = cv2.dilate(opening, kernel, iterations=3)
        distance = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_foreground = cv2.threshold(
            distance,
            options["distance_ratio"] * distance.max(),
            255,
            0,
        )
        sure_foreground = np.uint8(sure_foreground)
        unknown = cv2.subtract(sure_background, sure_foreground)
        number_labels, markers = cv2.connectedComponents(sure_foreground)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR), markers
        )
        result = image.copy()
        result[markers == -1] = [255, 0, 0]
        info["Detected foreground regions"] = str(max(0, number_labels - 1))
        return result, info

    raise ValueError("Selected processing method is not supported.")


# ---------------------------------------------------------
# SIDEBAR: METHOD AND PARAMETERS
# ---------------------------------------------------------
st.sidebar.markdown("## 🧪 VisionLab")
st.sidebar.caption("Choose a technique and adjust its parameters.")

categories = {
    "Basic": ["Original Image"],
    "Smoothing": ["Gaussian Blur", "Median Blur", "Bilateral Filter"],
    "Enhancement": ["Sharpening", "Histogram Equalization", "CLAHE"],
    "Thresholding": ["Binary Threshold", "Adaptive Threshold", "Otsu Threshold"],
    "Analysis": ["RGB Histogram", "Grayscale Histogram", "RGB Channel Separation"],
    "Edges & Contours": ["Canny Edge Detection", "Sobel Edge Detection", "Contour Detection"],
    "Morphology": ["Morphological Operations"],
    "Segmentation": ["K-Means Segmentation", "GrabCut Segmentation", "Watershed Segmentation"],
}

category = st.sidebar.selectbox("Category", list(categories.keys()))
method = st.sidebar.selectbox("Technique", categories[category])

options = {}

if method in ("Gaussian Blur", "Median Blur"):
    options["kernel"] = st.sidebar.slider("Kernel Size", 3, 21, 5, step=2)

elif method == "Bilateral Filter":
    options["diameter"] = st.sidebar.slider("Filter Diameter", 3, 15, 9, step=2)
    options["sigma_color"] = st.sidebar.slider("Sigma Color", 10, 150, 75)
    options["sigma_space"] = st.sidebar.slider("Sigma Space", 10, 150, 75)

elif method == "Binary Threshold":
    options["threshold"] = st.sidebar.slider("Threshold Value", 0, 255, 127)

elif method == "Adaptive Threshold":
    options["block_size"] = st.sidebar.selectbox(
        "Block Size", [3, 5, 7, 9, 11, 15, 21], index=4
    )
    options["constant"] = st.sidebar.slider("Constant C", 0, 20, 2)

elif method == "CLAHE":
    options["clip_limit"] = st.sidebar.slider(
        "Clip Limit", 1.0, 5.0, 2.0, step=0.5
    )
    options["tile_size"] = st.sidebar.selectbox("Tile Grid Size", [4, 8, 16], index=1)

elif method == "Canny Edge Detection":
    options["lower"] = st.sidebar.slider("Lower Threshold", 0, 255, 100)
    options["upper"] = st.sidebar.slider("Upper Threshold", 0, 255, 200)

elif method == "Sobel Edge Detection":
    options["direction"] = st.sidebar.selectbox("Sobel Direction", ["X", "Y", "Combined"])
    options["kernel"] = st.sidebar.selectbox("Kernel Size", [1, 3, 5, 7], index=1)

elif method == "Contour Detection":
    options["threshold"] = st.sidebar.slider("Contour Threshold", 0, 255, 127)

elif method == "Morphological Operations":
    options["operation"] = st.sidebar.selectbox(
        "Operation",
        ["Erosion", "Dilation", "Opening", "Closing", "Morphological Gradient"],
    )
    options["threshold"] = st.sidebar.slider("Threshold Value", 0, 255, 127)
    options["kernel_size"] = st.sidebar.selectbox("Kernel Size", [3, 5, 7, 9], index=1)
    options["kernel_shape"] = st.sidebar.selectbox(
        "Kernel Shape", ["Rectangle", "Ellipse", "Cross"]
    )
    options["iterations"] = st.sidebar.slider("Iterations", 1, 5, 1)

elif method == "K-Means Segmentation":
    options["clusters"] = st.sidebar.slider("Number of Clusters (K)", 2, 8, 3)
    st.sidebar.caption("Higher K values create more color groups.")

elif method == "GrabCut Segmentation":
    options["margin"] = st.sidebar.slider("Rectangle Margin (%)", 5, 35, 10)
    options["iterations"] = st.sidebar.slider("GrabCut Iterations", 1, 10, 5)

elif method == "Watershed Segmentation":
    options["foreground"] = st.sidebar.selectbox(
        "Foreground Type", ["Bright Objects", "Dark Objects"]
    )
    options["distance_ratio"] = st.sidebar.slider(
        "Foreground Distance Ratio", 0.1, 0.9, 0.5, step=0.1
    )
    options["kernel_size"] = st.sidebar.selectbox("Kernel Size", [3, 5, 7], index=1)


# ---------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------
st.markdown('<div class="main-title">VisionLab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">An interactive workspace for image processing, enhancement, edge detection and segmentation.</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload an image to begin",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG.",
)

if uploaded_file is None:
    st.info("Upload an image to start exploring the processing tools.")
    st.markdown("### Available tool groups")
    cols = st.columns(4)
    for col, name, description in zip(
        cols,
        ["Smoothing", "Enhancement", "Edge Detection", "Segmentation"],
        [
            "Reduce image noise and smooth details.",
            "Improve sharpness, contrast and visibility.",
            "Detect edges and object boundaries.",
            "Separate an image into meaningful regions.",
        ],
    ):
        with col:
            st.markdown(f"**{name}**")
            st.caption(description)
else:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(pil_image)
        height, width, channels = image_array.shape

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Width", f"{width:,} px")
        metric2.metric("Height", f"{height:,} px")
        metric3.metric("Channels", channels)
        metric4.metric("Total Pixels", f"{width * height:,}")

        st.divider()

        with st.spinner(f"Applying {method}..."):
            processed_image, info = process_image(image_array, method, options)

        if "histogram" in info:
            st.subheader("Image Histogram")
            fig = create_histogram(
                image_array, grayscale=(info["histogram"] == "grayscale")
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        elif "channels" in info:
            st.subheader("RGB Channel Separation")
            channel_cols = st.columns(3)
            channel_names = ["Red Channel", "Green Channel", "Blue Channel"]
            for col, channel, name in zip(channel_cols, info["channels"], channel_names):
                with col:
                    st.image(channel, caption=name, clamp=True, use_container_width=True)

        else:
            st.subheader("Image Comparison")
            original_col, result_col = st.columns(2, gap="large")
            with original_col:
                st.markdown("**Original Image**")
                st.image(image_array, use_container_width=True)
            with result_col:
                st.markdown(f"**{method}**")
                st.image(processed_image, use_container_width=True)

            output = BytesIO()
            Image.fromarray(processed_image).save(output, format="PNG")
            st.download_button(
                "⬇️ Download Processed Image",
                data=output.getvalue(),
                file_name="processed_image.png",
                mime="image/png",
                use_container_width=True,
            )

            if "mask" in info:
                with st.expander("View Foreground Mask"):
                    st.image(
                        info["mask"],
                        caption="GrabCut Foreground Mask",
                        clamp=True,
                        use_container_width=True,
                    )

        if info:
            visible_info = {
                key: value
                for key, value in info.items()
                if key not in ("mask", "channels", "histogram")
            }
            if visible_info:
                with st.expander("Processing information"):
                    for key, value in visible_info.items():
                        st.write(f"**{key}:** {value}")

    except Exception as error:
        st.error(f"An error occurred while processing the image: {error}")
        st.caption("Try another image or adjust the processing parameters.")
