import cv2
import os
import numpy as np
import requests
from io import BytesIO
from PIL import Image
import tempfile
import subprocess
import vtracer


class ImageToLineDrawing:
    """
    Converts photos to engineering-style line drawings in SVG format.
    Uses advanced preprocessing and VTracer for high-quality vectorization.
    """
    
    def __init__(self, filter_speckle=4, color_precision=6, corner_threshold=60,
                 mode='spline', hierarchical='stacked', path_precision=8):
        """
        Initialize the processor with VTracer-compatible parameters.
        
        Args:
            filter_speckle: Discard patches smaller than X px (default: 4)
            color_precision: Bits to use in RGB channel (default: 6)
            corner_threshold: Min angle to be corner in degrees (default: 60)
            mode: Fitting mode - 'pixel', 'polygon', or 'spline' (default: 'spline')
            hierarchical: 'stacked' or 'cutout' (default: 'stacked')
            path_precision: Decimal places in path string (default: 8)
        """
        self.filter_speckle = filter_speckle
        self.color_precision = color_precision
        self.corner_threshold = corner_threshold
        self.mode = mode
        self.hierarchical = hierarchical
        self.path_precision = path_precision
    
    def download_image(self, url):
        """Download image from URL."""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    
    def preprocess_for_line_drawing(self, image):
        """
        Advanced preprocessing for engineering-style line drawings.
        Enhances edges and simplifies colors for better vectorization.
        """
        img_array = np.array(image.convert('RGB'))
        
        # Convert to LAB color space for better color processing
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to L-channel for better contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        
        # Merge back
        lab = cv2.merge([l_channel, a_channel, b_channel])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Bilateral filter to smooth colors while preserving edges
        enhanced = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)
        
        # Edge-preserving smoothing
        enhanced = cv2.edgePreservingFilter(enhanced, flags=cv2.RECURS_FILTER, 
                                           sigma_s=60, sigma_r=0.4)
        
        # Sharpen edges
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return Image.fromarray(enhanced)
    
    def create_line_drawing_mask(self, image):
        """
        Create a clean binary mask emphasizing important edges.
        This is used for fallback when VTracer is not available.
        """
        img_array = np.array(image.convert('RGB'))
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Apply multiple edge detection methods and combine
        # Canny edges
        edges_canny = cv2.Canny(gray, 50, 150)
        
        # Sobel edges
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges_sobel = np.uint8(np.sqrt(sobelx**2 + sobely**2))
        _, edges_sobel = cv2.threshold(edges_sobel, 50, 255, cv2.THRESH_BINARY)
        
        # Combine edge detections
        edges = cv2.bitwise_or(edges_canny, edges_sobel)
        
        # Morphological operations to connect nearby edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, kernel, iterations=1)
        
        # Remove small noise
        edges = cv2.medianBlur(edges, 3)
        
        return edges
    
    def vectorize_with_vtracer(self, image_path, output_path):
        """
        Vectorize using vtracer (using correct function from documentation)
        """
        try:
            import vtracer
            
            # Convert image to SVG using the correct function name
            vtracer.convert_image_to_svg_py(
                image_path,
                output_path,
                colormode='binary',        # Good for line art, much faster
                hierarchical='stacked',    # ["stacked"] or "cutout"
                mode='spline',             # ["spline"] "polygon", or "none"
                filter_speckle=4,          # default: 4
                color_precision=6,         # default: 6
                layer_difference=16,       # default: 16
                corner_threshold=60,       # default: 60
                length_threshold=4.0,      # in [3.5, 10] default: 4.0
                max_iterations=10,         # default: 10
                splice_threshold=45,       # default: 45
                path_precision=3           # default: 8
            )
            
            # Read the generated SVG file
            with open(output_path, 'r', encoding='utf-8') as f:
                return f.read()
                
        except ImportError:
            print("Error: vtracer not installed. Run: pip install vtracer")
            return None
        except Exception as e:
            print(f"Vectorization error: {e}")
            return None
        
    def vectorize_with_potrace(self, image_path, output_path):
        """
        Vectorize using local potrace executable
        """
    
    
        # Convert to bitmap
        img = Image.open(image_path)
        mask = self.create_line_drawing_mask(img)
        
        # Save as PBM for potrace
        with tempfile.NamedTemporaryFile(suffix='.pbm', delete=False) as tmp_pbm:
            pbm_path = tmp_pbm.name
            cv2.imwrite(pbm_path, cv2.bitwise_not(mask))
        
        try:
            # Get the directory where this script is located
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
                '-o', output_path,
                '--tight',
                '--turdsize', '2',
                '--alphamax', '1.0',
                '--opttolerance', '0.2'
            ]
            
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            # Verify SVG was created
            if os.path.exists(output_path):
                with open(output_path, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                print(f"Error: SVG output not created at {output_path}")
                return None
                
        except subprocess.CalledProcessError as e:
            print(f"Potrace error: {e}")
            print(f"Stderr: {e.stderr}")
            return None
        except Exception as e:
            print(f"Unexpected error: {e}")
            return None
        finally:
            if os.path.exists(pbm_path):
                os.unlink(pbm_path)
    
    def optimize_svg(self, svg_content):
        """
        Optimize SVG using svgo.
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp_in:
            tmp_in.write(svg_content)
            tmp_in_path = tmp_in.name
        
        with tempfile.NamedTemporaryFile(mode='r', suffix='.svg', delete=False) as tmp_out:
            tmp_out_path = tmp_out.name
        
        try:
            cmd = [
                'svgo',
                tmp_in_path,
                '-o', tmp_out_path,
                '--multipass',
                '--pretty',
                '--indent=2',
                '--precision=2'
            ]
            
            subprocess.run(cmd, check=True, capture_output=True)
            
            with open(tmp_out_path, 'r') as f:
                return f.read()
                
        except (subprocess.CalledProcessError, FileNotFoundError):
            # If svgo fails or not available, return original
            print("SVGO optimization failed or not available, returning original SVG.")
            return svg_content
        finally:
            if os.path.exists(tmp_in_path):
                os.unlink(tmp_in_path)
            if os.path.exists(tmp_out_path):
                os.unlink(tmp_out_path)
    
    def process_image_from_url(self, url):
        """
        Main processing pipeline: URL -> Line Drawing SVG.
        """
        print("Downloading image...")
        image = self.download_image(url)
        
        print("Preprocessing image...")
        preprocessed = self.preprocess_for_line_drawing(image)
        
        # Save preprocessed image temporarily
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_input:
            input_path = tmp_input.name
            preprocessed.save(input_path, 'PNG')
        
        with tempfile.NamedTemporaryFile(suffix='.svg', delete=False) as tmp_output:
            output_path = tmp_output.name
        
        try:
            print("Vectorizing with VTracer...")
            try:
                svg_content = self.vectorize_with_vtracer(input_path, output_path)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"VTracer not available ({e}), falling back to potrace...")
                svg_content = self.vectorize_with_potrace(input_path, output_path)
            
            print("Optimizing SVG...")
            svg_content = self.optimize_svg(svg_content)
            
            return svg_content
            
        finally:
            if os.path.exists(input_path):
                os.unlink(input_path)
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def process_image_from_file(self, file_path):
        """Process image from local file path."""
        print(f"Loading image from {file_path}...")
        image = Image.open(file_path)
        
        print("Preprocessing image...")
        preprocessed = self.preprocess_for_line_drawing(image)
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_input:
            input_path = tmp_input.name
            preprocessed.save(input_path, 'PNG')
        
        with tempfile.NamedTemporaryFile(suffix='.svg', delete=False) as tmp_output:
            output_path = tmp_output.name
        
        print('Input image preprocessed and saved to temporary file.', input_path)
        print('Output SVG will be saved to temporary file.', output_path)
        try:
            print("Vectorizing...")
            try:
                svg_content = self.vectorize_with_potrace(input_path, output_path)
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("VTracer not available, using potrace...")
                svg_content = self.vectorize_with_potrace(input_path, output_path)
            
            print("Optimizing SVG...")
            svg_content = self.optimize_svg(svg_content)
            
            return svg_content
            
        finally:
            if os.path.exists(input_path):
                os.unlink(input_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


if __name__ == "__main__":
    processor = ImageToLineDrawing()
    
    # Example usage with URL
    
    # Example usage with local file
    file_path = "543-111.jpg"
    file_path = '88864359.webp'
    file_path = 'coyote engine.webp'
    svg_output = processor.process_image_from_file(file_path)
    with open("output_from_file3.svg", "w") as f:
        f.write(svg_output)