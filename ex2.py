import cv2
import numpy as np
from svgwrite import Drawing

def image_to_svg(
    input_path,
    output_svg_path,
    canny_threshold1=100,
    canny_threshold2=200,
    contour_mode=cv2.RETR_EXTERNAL,   # change to RETR_TREE if you want holes
    epsilon_factor=0.01               # lower = smoother, higher = more polygon-like
):
    """
    Convert raster image to SVG contours.
    """

    # ---- Load image ----
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError("Image not found or could not be loaded.")

    # ---- If the image has transparency, blend over white ----
    if img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        img = img[:, :, :3]
        bg = np.ones_like(img) * 255
        img = (img * alpha[..., None] + bg * (1 - alpha[..., None])).astype(np.uint8)

    # ---- Convert to grayscale ----
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---- Slight blur improves contour detection ----
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ---- Edge detection ----
    edges = cv2.Canny(gray_blur, canny_threshold1, canny_threshold2)

    # ---- Optionally close gaps in edges ----
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # ---- Find contours ----
    contours, _ = cv2.findContours(edges, contour_mode, cv2.CHAIN_APPROX_SIMPLE)

    # ---- Create SVG ----
    h, w = gray.shape
    dwg = Drawing(output_svg_path, size=(w, h))

    for cnt in contours:
        # Skip tiny noise contours
        if cv2.contourArea(cnt) < 10:
            continue

        # Polygon simplification
        epsilon = epsilon_factor * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        # Convert to path string: "M x,y L x,y L x,y Z"
        points = approx.reshape(-1, 2)
        path_cmd = f"M {points[0][0]},{points[0][1]} "
        path_cmd += " ".join(f"L {p[0]},{p[1]}" for p in points[1:])
        path_cmd += " Z"

        # Add stroke-only contour to SVG
        dwg.add(
            dwg.path(
                d=path_cmd,
                stroke="black",
                fill="none",
                stroke_width=1
            )
        )

    # ---- Save SVG ----
    dwg.save()
    print(f"SVG saved to: {output_svg_path}")


# -----------------------------
# Example usage
# -----------------------------
image_to_svg(
    input_path="543-111.jpg",
    output_svg_path="output.svg",
    canny_threshold1=80,
    canny_threshold2=180,
    contour_mode=cv2.RETR_EXTERNAL,  # use cv2.RETR_TREE to capture holes
    epsilon_factor=0.01
)
