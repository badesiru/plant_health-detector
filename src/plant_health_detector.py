"""
Plant Health Detector - Multi-Color Space Analysis
===================================================
Analyzes plant leaf images using BOTH HSV and YCbCr color spaces.
Allows comparison of methods for the IEEE report.

Features:
- HSV-based detection
- YCbCr-based detection
- Side-by-side comparison
- Method accuracy comparison

Authors: Aarushi Sinha & Siri Rao
Course: Digital Image Processing

References:
[1] Gonzalez & Woods, Digital Image Processing, 4th ed. - Ch. 7 Color Image Processing
[2] YCbCr color space separates luminance (Y) from chrominance (Cb, Cr)
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class PlantHealthDetector:
    """
    Detects plant health using multiple color space methods.
    Supports both HSV and YCbCr for comparison.
    """
    
    def __init__(self):
        # === HSV THRESHOLDS ===
        self.hsv_green_ranges = [
            (np.array([35, 40, 40]), np.array([85, 255, 255])),
            (np.array([35, 20, 20]), np.array([95, 255, 255])),
            (np.array([85, 20, 20]), np.array([100, 255, 255])),
        ]
        
        self.hsv_disease_ranges = [
            (np.array([15, 50, 50]), np.array([35, 255, 255])),
            (np.array([5, 50, 50]), np.array([20, 255, 255])),
            (np.array([0, 30, 30]), np.array([20, 200, 200])),
            (np.array([0, 10, 10]), np.array([30, 150, 100])),
            (np.array([0, 50, 30]), np.array([10, 255, 200])),
            (np.array([0, 0, 0]), np.array([180, 255, 50])),
        ]
        
        # === YCbCr THRESHOLDS ===
        # Y: Luminance (brightness) 0-255
        # Cb: Blue-difference chroma
        # Cr: Red-difference chroma
        # Green leaves: Low Cr (green), moderate Cb
        # Yellow/brown disease: Higher Cr, lower Cb
        
        self.ycrcb_green_ranges = [
            (np.array([30, 70, 70]), np.array([255, 140, 125])),
            (np.array([20, 60, 60]), np.array([200, 145, 120])),
        ]
        
        self.ycrcb_disease_ranges = [
            (np.array([40, 50, 130]), np.array([255, 130, 180])),
            (np.array([30, 60, 125]), np.array([200, 140, 175])),
            (np.array([0, 50, 100]), np.array([80, 150, 180])),
            (np.array([30, 40, 140]), np.array([220, 130, 200])),
        ]
        
        # Morphological kernels
        self.kernel_small = np.ones((3, 3), np.uint8)
        self.kernel_medium = np.ones((5, 5), np.uint8)
        self.kernel_large = np.ones((7, 7), np.uint8)
    
    def load_image(self, image_path):
        """Load and validate an image."""
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return None
        return image
    
    def preprocess(self, image, target_size=(500, 500)):
        """Preprocess: resize and denoise."""
        h, w = image.shape[:2]
        aspect = w / h
        
        if aspect > 1:
            new_w = target_size[0]
            new_h = int(new_w / aspect)
        else:
            new_h = target_size[1]
            new_w = int(new_h * aspect)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        denoised = cv2.bilateralFilter(resized, 9, 75, 75)
        
        return denoised
    
    def convert_to_hsv(self, image):
        """Convert BGR to HSV color space."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    def convert_to_ycrcb(self, image):
        """
        Convert BGR to YCrCb color space.
        
        YCrCb separates:
        - Y: Luminance (brightness)
        - Cr: Red-difference chroma component
        - Cb: Blue-difference chroma component
        
        This separation makes it more robust to lighting variations.
        Based on Gonzalez & Woods Ch. 7.
        """
        return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    
    def segment_leaf(self, image):
        """Segment leaf from background."""
        hsv = self.convert_to_hsv(image)
        
        saturation = hsv[:, :, 1]
        _, sat_mask = cv2.threshold(saturation, 25, 255, cv2.THRESH_BINARY)
        
        value = hsv[:, :, 2]
        _, val_mask_low = cv2.threshold(value, 20, 255, cv2.THRESH_BINARY)
        _, val_mask_high = cv2.threshold(value, 250, 255, cv2.THRESH_BINARY_INV)
        val_mask = cv2.bitwise_and(val_mask_low, val_mask_high)
        
        leaf_mask = cv2.bitwise_and(sat_mask, val_mask)
        
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, self.kernel_large)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, self.kernel_medium)
        
        contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            leaf_mask_clean = np.zeros_like(leaf_mask)
            cv2.drawContours(leaf_mask_clean, [largest_contour], -1, 255, -1)
            return leaf_mask_clean
        
        return leaf_mask
    
    # ==================== HSV METHODS ====================
    
    def segment_healthy_hsv(self, image, leaf_mask=None):
        """Segment healthy regions using HSV color space."""
        hsv = self.convert_to_hsv(image)
        
        green_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_green_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            green_mask = cv2.bitwise_or(green_mask, mask)
        
        if leaf_mask is not None:
            green_mask = cv2.bitwise_and(green_mask, leaf_mask)
        
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, self.kernel_small)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, self.kernel_small)
        
        return green_mask
    
    def segment_disease_hsv(self, image, leaf_mask=None):
        """Segment diseased regions using HSV color space."""
        hsv = self.convert_to_hsv(image)
        
        disease_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_disease_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            disease_mask = cv2.bitwise_or(disease_mask, mask)
        
        if leaf_mask is not None:
            disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)
        
        green_mask = self.segment_healthy_hsv(image, leaf_mask)
        disease_mask = cv2.bitwise_and(disease_mask, cv2.bitwise_not(green_mask))
        
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, self.kernel_small)
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, self.kernel_small)
        
        return disease_mask
    
    # ==================== YCbCr METHODS ====================
    
    def segment_healthy_ycrcb(self, image, leaf_mask=None):
        """Segment healthy regions using YCbCr color space."""
        ycrcb = self.convert_to_ycrcb(image)
        
        green_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for lower, upper in self.ycrcb_green_ranges:
            mask = cv2.inRange(ycrcb, lower, upper)
            green_mask = cv2.bitwise_or(green_mask, mask)
        
        if leaf_mask is not None:
            green_mask = cv2.bitwise_and(green_mask, leaf_mask)
        
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, self.kernel_small)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, self.kernel_small)
        
        return green_mask
    
    def segment_disease_ycrcb(self, image, leaf_mask=None):
        """Segment diseased regions using YCbCr color space."""
        ycrcb = self.convert_to_ycrcb(image)
        
        disease_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for lower, upper in self.ycrcb_disease_ranges:
            mask = cv2.inRange(ycrcb, lower, upper)
            disease_mask = cv2.bitwise_or(disease_mask, mask)
        
        if leaf_mask is not None:
            disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)
        
        green_mask = self.segment_healthy_ycrcb(image, leaf_mask)
        disease_mask = cv2.bitwise_and(disease_mask, cv2.bitwise_not(green_mask))
        
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, self.kernel_small)
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, self.kernel_small)
        
        return disease_mask
    
    # ==================== SCORING ====================
    
    def calculate_scores(self, healthy_mask, disease_mask, leaf_mask):
        """Calculate health and disease percentages."""
        total = cv2.countNonZero(leaf_mask)
        if total == 0:
            return 0.0, 0.0
        
        healthy = cv2.countNonZero(healthy_mask)
        disease = cv2.countNonZero(disease_mask)
        
        return round((healthy / total) * 100, 2), round((disease / total) * 100, 2)
    
    # ==================== VISUALIZATION ====================
    
    def create_visualization(self, original, healthy_mask, disease_mask, 
                            health_score, disease_score, method_name):
        """Create visualization with overlays and scores."""
        viz = original.copy()
        
        green_overlay = np.zeros_like(original)
        green_overlay[:] = (0, 255, 0)
        
        red_overlay = np.zeros_like(original)
        red_overlay[:] = (0, 0, 255)
        
        alpha = 0.35
        
        healthy_region = cv2.bitwise_and(green_overlay, green_overlay, mask=healthy_mask)
        viz = cv2.addWeighted(viz, 1, healthy_region, alpha, 0)
        
        unhealthy_region = cv2.bitwise_and(red_overlay, red_overlay, mask=disease_mask)
        viz = cv2.addWeighted(viz, 1, unhealthy_region, alpha, 0)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        
        text1 = f"{method_name}"
        text2 = f"Health: {health_score}%"
        text3 = f"Disease: {disease_score}%"
        
        cv2.rectangle(viz, (5, 5), (130, 60), (0, 0, 0), -1)
        
        if health_score >= 70:
            health_color = (0, 255, 0)
        elif health_score >= 40:
            health_color = (0, 255, 255)
        else:
            health_color = (0, 0, 255)
        
        cv2.putText(viz, text1, (10, 18), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(viz, text2, (10, 35), font, font_scale, health_color, thickness)
        cv2.putText(viz, text3, (10, 52), font, font_scale, (0, 0, 255), thickness)
        
        return viz
    
    # ==================== MAIN ANALYSIS ====================
    
    def analyze(self, image_path, save_output=True, output_dir="output"):
        """
        Complete analysis using both HSV and YCbCr methods.
        Returns comparison results.
        """
        image = self.load_image(image_path)
        if image is None:
            return None
        
        processed = self.preprocess(image)
        leaf_mask = self.segment_leaf(processed)
        
        # === HSV Analysis ===
        hsv_healthy = self.segment_healthy_hsv(processed, leaf_mask)
        hsv_disease = self.segment_disease_hsv(processed, leaf_mask)
        hsv_health_score, hsv_disease_score = self.calculate_scores(
            hsv_healthy, hsv_disease, leaf_mask
        )
        hsv_viz = self.create_visualization(
            processed, hsv_healthy, hsv_disease, 
            hsv_health_score, hsv_disease_score, "HSV"
        )
        
        # === YCbCr Analysis ===
        ycrcb_healthy = self.segment_healthy_ycrcb(processed, leaf_mask)
        ycrcb_disease = self.segment_disease_ycrcb(processed, leaf_mask)
        ycrcb_health_score, ycrcb_disease_score = self.calculate_scores(
            ycrcb_healthy, ycrcb_disease, leaf_mask
        )
        ycrcb_viz = self.create_visualization(
            processed, ycrcb_healthy, ycrcb_disease,
            ycrcb_health_score, ycrcb_disease_score, "YCbCr"
        )
        
        # Save outputs
        if save_output:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            input_name = Path(image_path).stem
            
            cv2.imwrite(str(output_path / f"{input_name}_hsv.jpg"), hsv_viz)
            cv2.imwrite(str(output_path / f"{input_name}_ycrcb.jpg"), ycrcb_viz)
            
            # Side-by-side comparison
            comparison = np.hstack([processed, hsv_viz, ycrcb_viz])
            cv2.imwrite(str(output_path / f"{input_name}_comparison.jpg"), comparison)
            
            print(f"Saved: {input_name}_comparison.jpg")
        
        results = {
            "image_path": str(image_path),
            "hsv": {
                "health_score": hsv_health_score,
                "disease_score": hsv_disease_score,
                "healthy_mask": hsv_healthy,
                "disease_mask": hsv_disease,
                "visualization": hsv_viz
            },
            "ycrcb": {
                "health_score": ycrcb_health_score,
                "disease_score": ycrcb_disease_score,
                "healthy_mask": ycrcb_healthy,
                "disease_mask": ycrcb_disease,
                "visualization": ycrcb_viz
            },
            "leaf_mask": leaf_mask,
            "processed": processed
        }
        
        return results
    
    def get_interpretation(self, health_score, disease_score):
        """Provide human-readable interpretation."""
        if health_score >= 85 and disease_score < 5:
            return "Excellent"
        elif health_score >= 70 and disease_score < 15:
            return "Good"
        elif health_score >= 50 and disease_score < 30:
            return "Fair"
        elif health_score >= 30:
            return "Poor"
        else:
            return "Critical"


def main():
    import sys
    
    detector = PlantHealthDetector()
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        print("Usage: python plant_health_detector.py <image_path>")
        return
    
    print(f"Analyzing: {image_path}")
    print("-" * 60)
    
    results = detector.analyze(image_path)
    
    if results:
        print(f"{'Method':<10} {'Health':>10} {'Disease':>10} {'Interpretation':>15}")
        print("-" * 60)
        print(f"{'HSV':<10} {results['hsv']['health_score']:>9}% {results['hsv']['disease_score']:>9}% "
              f"{detector.get_interpretation(results['hsv']['health_score'], results['hsv']['disease_score']):>15}")
        print(f"{'YCbCr':<10} {results['ycrcb']['health_score']:>9}% {results['ycrcb']['disease_score']:>9}% "
              f"{detector.get_interpretation(results['ycrcb']['health_score'], results['ycrcb']['disease_score']):>15}")
        print("-" * 60)


if __name__ == "__main__":
    main()