import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image
import tempfile
import subprocess
import os
from datetime import datetime

class ImageToLineDrawing:
    """
    Converts photos to engineering-style line drawings in SVG format.
    Uses Canny edge detection and potrace for vectorization.
    """
    
    def __init__(self, edge_threshold_low=10, edge_threshold_high=50, 
                 gaussian_blur=15, line_simplification=1):
        """
        Initialize the processor with configurable parameters.
        
        Args:
            edge_threshold_low: Lower threshold for Canny edge detection
            edge_threshold_high: Upper threshold for Canny edge detection
            gaussian_blur: Size of Gaussian blur kernel (must be odd)
            line_simplification: Tolerance for line simplification
        """
        self.edge_threshold_low = edge_threshold_low
        self.edge_threshold_high = edge_threshold_high
        self.gaussian_blur = gaussian_blur if gaussian_blur % 2 == 1 else gaussian_blur + 1
        self.line_simplification = line_simplification
    
    def save_debug_image(self, img, step_name):
        """Save intermediate images to a debug folder for inspection.
        Handles PIL Image and numpy arrays (grayscale / RGB).
        """
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            debug_dir = os.path.join(script_dir, 'debug_outputs')
            os.makedirs(debug_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{step_name}_{timestamp}.png"
            path = os.path.join(debug_dir, filename)

            # PIL Image
            if isinstance(img, Image.Image):
                arr = np.array(img.convert('RGB'))
                cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                print(f"Saved debug image: {path}")
                return path

            # numpy array
            if isinstance(img, np.ndarray):
                if img.ndim == 2:
                    cv2.imwrite(path, img)
                elif img.ndim == 3 and img.shape[2] == 3:
                    # assume RGB
                    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                else:
                    cv2.imwrite(path, img)

                print(f"Saved debug image: {path}")
                return path

            # fallback
            arr = np.array(img)
            cv2.imwrite(path, arr)
            print(f"Saved debug image: {path}")
            return path
        except Exception as e:
            print(f"Failed to save debug image for {step_name}: {e}")
            return None
    
    def download_image(self, url):
        """Download image from URL."""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
        # Save original downloaded image for debugging
        try:
            self.save_debug_image(img, 'downloaded')
        except Exception:
            pass
        return img
    
    def preprocess_image(self, image):
        """
        Preprocess the image for edge detection.
        Converts to grayscale and applies adaptive histogram equalization.
        """
        # Convert PIL to OpenCV format
        img_array = np.array(image)
        
        # Convert to grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Save preprocessed image for debugging
        try:
            self.save_debug_image(enhanced, 'preprocessed')
        except Exception:
            pass
        
        return enhanced
    
    def detect_edges(self, image):
        """
        Detect edges using Canny edge detector with preprocessing.
        """
        # Apply bilateral filter to reduce noise while keeping edges sharp
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        try:
            self.save_debug_image(denoised, 'denoised')
        except Exception:
            pass
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(denoised, (self.gaussian_blur, self.gaussian_blur), 0)
        try:
            self.save_debug_image(blurred, 'blurred')
        except Exception:
            pass
        
        # Canny edge detection
        edges = cv2.Canny(blurred, self.edge_threshold_low, self.edge_threshold_high)
        try:
            self.save_debug_image(edges, 'edges_before_morph')
        except Exception:
            pass
        
        # Morphological operations to clean up edges
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_GRADIENT, kernel)
        try:
            self.save_debug_image(edges, 'edges_after_morph')
        except Exception:
            pass
        
        return edges

    def detect_edges(self, image):
        """
        Detect edges using Canny edge detector with preprocessing.
        """
        # Try a grid of Canny thresholds and Gaussian blur values, save debug images for each
        canny_params = [
            (25, 75, 3),
            (10, 50, 3),
            (50, 150, 3),
            (75, 200, 5),
            (100, 250, 7),
            (150, 300, 9)
        ]
        best_edges = None
        for low, high, blur in canny_params:
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
            blurred = cv2.GaussianBlur(denoised, (blur, blur), 0)
            edges = cv2.Canny(blurred, low, high)
            kernel = np.ones((2, 2), np.uint8)
            edges_morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            self.save_debug_image(denoised, f'denoised_canny_{low}_{high}_blur_{blur}')
            self.save_debug_image(blurred, f'blurred_canny_{low}_{high}_blur_{blur}')
            self.save_debug_image(edges, f'edges_canny_{low}_{high}_blur_{blur}')
            self.save_debug_image(edges_morph, f'edges_morph_canny_{low}_{high}_blur_{blur}')
            # Optionally, pick the first or let user choose later
            if best_edges is None:
                best_edges = edges_morph
        return best_edges
    
    def edges_to_svg_with_potrace(self, edges, width, height):
        """
        Convert edge bitmap to SVG using potrace.
        """
        # Create temporary files
        with tempfile.NamedTemporaryFile(suffix='.pbm', delete=False) as tmp_pbm:
            pbm_path = tmp_pbm.name
        
        with tempfile.NamedTemporaryFile(suffix='.svg', delete=False) as tmp_svg:
            svg_path = tmp_svg.name
        
        try:
            # Invert edges (potrace expects black on white)
            inverted = cv2.bitwise_not(edges)
            try:
                self.save_debug_image(inverted, 'inverted_for_potrace')
            except Exception:
                pass
            
            # Save as PBM (Portable Bitmap)
            cv2.imwrite(pbm_path, inverted)
            
            script_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Construct full path to potrace.exe
            potrace_dir = os.path.join(script_dir, 'potrace-1.16.win64')
            potrace_path = os.path.join(potrace_dir, 'potrace.exe')
            
            # Verify the file exists
            if not os.path.exists(potrace_path):
                print(f"Error: potrace.exe not found at {potrace_path}")
                return None
            
            print(f"Using potrace from: {potrace_path}")
            
            cmd = [
                potrace_path,
                pbm_path,
                '-s',  # SVG output
                '-o', svg_path,
                '--tight',
                '--turdsize', '2',
                '--alphamax', '1.0',
                '--opttolerance', '0.2'
            ]
            
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            # Verify SVG was created
            if os.path.exists(svg_path):
                with open(svg_path, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                print(f"Error: SVG output not created at {svg_path}")
                return None
            
            return svg_content
            
        finally:
            # Clean up temporary files
            if os.path.exists(pbm_path):
                os.unlink(pbm_path)
            if os.path.exists(svg_path):
                os.unlink(svg_path)
    
    def edges_to_svg_manual(self, edges, width, height):
        """
        Fallback method: Convert edges to SVG using contour detection.
        Used if potrace is not available.
        """
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        # Save a debug image showing contours drawn on white background
        try:
            blank = np.ones((height, width), dtype=np.uint8) * 255
            cv2.drawContours(blank, contours, -1, (0), 1)
            self.save_debug_image(blank, 'manual_contours')
        except Exception:
            pass
        
        # Start SVG
        svg_lines = [
            f'<?xml version="1.0" standalone="no"?>',
            f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
            f'<g fill="none" stroke="black" stroke-width="1">'
        ]
        
        # Convert each contour to a polyline
        for contour in contours:
            if len(contour) < 3:  # Skip very small contours
                continue
            
            # Simplify contour
            epsilon = self.line_simplification
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            points = ' '.join([f"{pt[0][0]},{pt[0][1]}" for pt in approx])
            svg_lines.append(f'<polyline points="{points}"/>')
        
        svg_lines.extend(['</g>', '</svg>'])
        return '\n'.join(svg_lines)
    
    def optimize_svg(self, svg_content):
        """
        Optimize SVG using svgo if available, otherwise return as-is.
        """
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp_in:
                tmp_in.write(svg_content)
                tmp_in_path = tmp_in.name
            
            with tempfile.NamedTemporaryFile(mode='r', suffix='.svg', delete=False) as tmp_out:
                tmp_out_path = tmp_out.name
            
            try:
                # Run svgo
                subprocess.run([
                    'svgo',
                    tmp_in_path,
                    '-o', tmp_out_path,
                    '--multipass'
                ], check=True, capture_output=True)
                
                # Read optimized SVG
                with open(tmp_out_path, 'r') as f:
                    optimized = f.read()
                
                return optimized
                
            finally:
                if os.path.exists(tmp_in_path):
                    os.unlink(tmp_in_path)
                if os.path.exists(tmp_out_path):
                    os.unlink(tmp_out_path)
        
        except (subprocess.CalledProcessError, FileNotFoundError):
            # svgo not available or failed, return original
            return svg_content
    
    def process_image_from_url(self, url):
        """
        Main processing pipeline: URL -> Line Drawing SVG.
        """
        # Download image
        print("Downloading image...")
        image = self.download_image(url)
        width, height = image.size
        
        # Preprocess
        print("Preprocessing...")
        preprocessed = self.preprocess_image(image)
        
        # Detect edges
        print("Detecting edges...")
        edges = self.detect_edges(preprocessed)
        
        # Convert to SVG
        print("Converting to SVG...")
        try:
            svg_content = self.edges_to_svg_with_potrace(edges, width, height)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Potrace not available, using manual method...")
            svg_content = self.edges_to_svg_manual(edges, width, height)
        
        # Optimize
        print("Optimizing SVG...")
        svg_content = self.optimize_svg(svg_content)
        
        return svg_content
    
    def process_image_from_file(self, file_path):
        """Process image from local file path."""
        image = Image.open(file_path)
        # Save original image from file for debugging
        try:
            self.save_debug_image(image, 'original_from_file')
        except Exception:
            pass
        width, height = image.size
        
        preprocessed = self.preprocess_image(image)
        edges = self.detect_edges(preprocessed)
        
        try:
            svg_content = self.edges_to_svg_with_potrace(edges, width, height)
        except (subprocess.CalledProcessError, FileNotFoundError):
            svg_content = self.edges_to_svg_manual(edges, width, height)
        
        svg_content = self.optimize_svg(svg_content)
        return svg_content



if __name__ == "__main__":
    processor = ImageToLineDrawing()
    
    # Example usage with URL
    
    # Example usage with local file
    file_path = "543-111.jpg"
    file_path = '88864359.webp'
    #file_path = 'coyote engine.webp'
    svg_output = processor.process_image_from_file(file_path)
    with open("output_from_file3.svg", "w") as f:
        f.write(svg_output)