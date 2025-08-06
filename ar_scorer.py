#!/usr/bin/env python3
"""
AR Go Board Scorer

This script uses OpenCV to detect a Go board in an image, correct the perspective,
detect stones, compute territory using goscorer, and overlay the results as an
AR view back onto the original image.

Features:
- Automatic Go board detection and perspective correction
- Board size detection (9x9, 13x13, 19x19)
- Stone detection and classification
- Territory scoring using goscorer
- AR overlay with territory visualization

Author: Based on goscorer by lightvector
"""

import cv2
import numpy as np
import argparse
import sys
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import logging

# Import goscorer
try:
    import goscorer
    from goscorer import EMPTY, BLACK, WHITE, territory_scoring
except ImportError:
    print("Error: goscorer package not found. Please install it first:")
    print("pip install -e /path/to/goscorer")
    sys.exit(1)


@dataclass
class BoardDetection:
    """Results of board detection"""

    corners: np.ndarray  # 4 corner points of the board
    size: int  # Board size (9, 13, or 19)
    homography: np.ndarray  # Transformation matrix
    corrected_image: np.ndarray  # Perspective-corrected image
    grid_size: int  # Pixel size of corrected board


class ARGoScorer:
    """Main class for AR Go board scoring"""

    def __init__(self, debug: bool = False):
        self.debug = debug
        self.logger = self._setup_logging()

        # Parameters for board detection
        self.min_board_area = 10000  # Minimum area for board detection
        self.approx_epsilon = 0.02  # Epsilon for contour approximation
        self.grid_sizes = [9, 13, 19]  # Supported board sizes

        # Parameters for stone detection
        self.stone_threshold = 0.3  # Threshold for stone detection
        self.min_stone_area = 100  # Minimum area for stone detection

    def _setup_logging(self) -> logging.Logger:
        """Setup logging"""
        logger = logging.getLogger("ar_go_scorer")
        logger.setLevel(logging.DEBUG if self.debug else logging.INFO)

        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(levelname)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        return logger

    def detect_board(self, image: np.ndarray) -> Optional[BoardDetection]:
        """
        Detect Go board in the image and return board detection results
        """
        self.logger.info("Starting board detection...")

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)

        # Apply adaptive threshold to get binary image
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, -1
        )

        if self.debug:
            cv2.imshow("Binary Image", binary)
            cv2.waitKey(0)

        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        # display contours for debugging
        if self.debug:
            debug_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(debug_image, contours, -1, (0, 255, 0), 10)
            cv2.imshow("Contours", debug_image)
            cv2.waitKey(0)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_board_area:
                continue

            # Approximate contour to polygon
            epsilon = self.approx_epsilon * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            # Look for quadrilateral (4 corners)
            if len(approx) == 4:
                self.logger.info(f"Found potential board with area {area}")

                # Order corners (top-left, top-right, bottom-right, bottom-left)
                corners = self._order_corners(approx.reshape(4, 2))

                # Determine board size and apply perspective correction
                board_detection = self._analyze_board(image, corners)
                if board_detection:
                    return board_detection

        self.logger.error("No board detected in image")
        return None

    def _order_corners(self, points: np.ndarray) -> np.ndarray:
        """Order corners in clockwise order starting from top-left"""
        # Calculate center point
        center = np.mean(points, axis=0)

        # Sort points by angle from center
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        sorted_indices = np.argsort(angles)

        # Reorder to start from top-left
        ordered_points = points[sorted_indices]

        # Find top-left (smallest sum of coordinates)
        sums = np.sum(ordered_points, axis=1)
        top_left_idx = np.argmin(sums)

        # Reorder starting from top-left
        ordered_points = np.roll(ordered_points, -top_left_idx, axis=0)

        return ordered_points.astype(np.float32)

    def _analyze_board(
        self, image: np.ndarray, corners: np.ndarray
    ) -> Optional[BoardDetection]:
        """Analyze detected board to determine size and create corrected image"""

        # Calculate board size for perspective correction
        width = max(
            np.linalg.norm(corners[0] - corners[1]),
            np.linalg.norm(corners[2] - corners[3]),
        )
        height = max(
            np.linalg.norm(corners[0] - corners[3]),
            np.linalg.norm(corners[1] - corners[2]),
        )

        # Use square aspect ratio
        grid_size = int(max(width, height))

        # Define destination points for perspective correction
        dst_points = np.array(
            [[0, 0], [grid_size, 0], [grid_size, grid_size], [0, grid_size]],
            dtype=np.float32,
        )

        # Calculate homography
        homography = cv2.getPerspectiveTransform(corners, dst_points)

        # Apply perspective correction
        corrected = cv2.warpPerspective(image, homography, (grid_size, grid_size))

        # Determine board size by analyzing grid lines
        board_size = self._detect_board_size(corrected)

        if board_size is None:
            self.logger.warning("Could not determine board size")
            return None

        self.logger.info(f"Detected {board_size}x{board_size} board")

        return BoardDetection(
            corners=corners,
            size=board_size,
            homography=homography,
            corrected_image=corrected,
            grid_size=grid_size,
        )

    def _detect_board_size(self, corrected_image: np.ndarray) -> Optional[int]:
        """Detect board size by analyzing grid lines"""
        gray = cv2.cvtColor(corrected_image, cv2.COLOR_BGR2GRAY)

        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Detect lines using Hough transform
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)

        if lines is None:
            return None

        # Separate horizontal and vertical lines
        horizontal_lines = []
        vertical_lines = []
        self.detected_lines = []  # Store lines for visualization

        for line in lines:
            rho, theta = line[0]
            self.detected_lines.append((rho, theta))
            if abs(theta) < np.pi / 4 or abs(theta - np.pi) < np.pi / 4:
                horizontal_lines.append(rho)
            elif abs(theta - np.pi / 2) < np.pi / 4:
                vertical_lines.append(rho)

        # Count unique lines (with tolerance)
        h_count = len(self._group_similar_values(horizontal_lines, tolerance=20))
        v_count = len(self._group_similar_values(vertical_lines, tolerance=20))

        # Determine board size based on line count
        line_count = min(h_count, v_count)

        for size in self.grid_sizes:
            if abs(line_count - (size + 1)) <= 2:  # Allow some tolerance
                return size

        # If exact match not found, use heuristics
        if line_count >= 18:
            return 19
        elif line_count >= 12:
            return 13
        elif line_count >= 8:
            return 9

        return None

    def _group_similar_values(
        self, values: List[float], tolerance: float
    ) -> List[List[float]]:
        """Group similar values within tolerance"""
        if not values:
            return []

        sorted_values = sorted(values)
        groups = []
        current_group = [sorted_values[0]]

        for value in sorted_values[1:]:
            if abs(value - current_group[-1]) <= tolerance:
                current_group.append(value)
            else:
                groups.append(current_group)
                current_group = [value]

        groups.append(current_group)
        return groups

    def detect_stones(self, board_detection: BoardDetection) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Detect stones on the corrected board image"""
        self.logger.info("Detecting stones...")

        corrected = board_detection.corrected_image
        size = board_detection.size
        grid_size = board_detection.grid_size

        # Initialize stone matrix
        stones = np.full((size, size), EMPTY, dtype=int)
        detected_stones = []  # Store stone positions and types for visualization

        # Calculate cell size
        cell_size = grid_size // (size + 1)
        offset = cell_size // 2

        # Convert to different color spaces for better stone detection
        gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(corrected, cv2.COLOR_BGR2HSV)

        for row in range(size):
            for col in range(size):
                # Calculate intersection point
                x = offset + col * cell_size
                y = offset + row * cell_size

                # Extract region around intersection
                margin = cell_size // 3
                roi_gray = gray[y - margin : y + margin, x - margin : x + margin]
                roi_hsv = hsv[y - margin : y + margin, x - margin : x + margin]

                if roi_gray.size == 0:
                    continue

                # Detect stone type
                stone_type = self._classify_stone(roi_gray, roi_hsv)
                stones[row, col] = stone_type

                if stone_type != EMPTY:
                    detected_stones.append((x, y, stone_type))
                    if self.debug:
                        stone_name = "BLACK" if stone_type == BLACK else "WHITE"
                        self.logger.debug(f"Stone detected at ({row}, {col}): {stone_name}")

        return stones, detected_stones

    def _classify_stone(self, roi_gray: np.ndarray, roi_hsv: np.ndarray) -> int:
        """Classify a region as empty, black stone, or white stone"""
        if roi_gray.size == 0:
            return EMPTY

        # Calculate statistics
        mean_intensity = np.mean(roi_gray)
        std_intensity = np.std(roi_gray)

        # Use circular mask to focus on center
        h, w = roi_gray.shape
        center = (h // 2, w // 2)
        y, x = np.ogrid[:h, :w]
        mask = (x - center[1]) ** 2 + (y - center[0]) ** 2 <= (min(h, w) // 3) ** 2

        if np.sum(mask) == 0:
            return EMPTY

        masked_intensity = np.mean(roi_gray[mask])

        # Detect stones based on intensity and uniformity
        # Black stones: low intensity, relatively uniform
        if masked_intensity < 80 and std_intensity < 30:
            return BLACK

        # White stones: high intensity, relatively uniform
        elif masked_intensity > 150 and std_intensity < 40:
            return WHITE

        return EMPTY

    def score_game(self, stones: np.ndarray) -> List[List[Any]]:
        """Score the game using goscorer"""
        self.logger.info("Scoring game...")

        # Convert to list format expected by goscorer
        stone_list = stones.tolist()

        # Create marked_dead matrix (no stones marked as dead initially)
        marked_dead = [
            [False for _ in range(len(stone_list[0]))] for _ in range(len(stone_list))
        ]

        # Calculate territory scoring
        scoring_results = territory_scoring(stone_list, marked_dead)

        return scoring_results

    def create_ar_overlay(
        self,
        original_image: np.ndarray,
        board_detection: BoardDetection,
        scoring_results: List[List[Any]],
        detected_stones: List[Tuple[int, int, int]]
    ) -> np.ndarray:
        """Create AR overlay on original image"""
        self.logger.info("Creating AR overlay...")

        # Create overlay on corrected image first
        corrected_overlay = self._create_corrected_overlay(
            board_detection.corrected_image, board_detection.size, scoring_results, detected_stones
        )

        # Transform back to original perspective
        inverse_homography = np.linalg.inv(board_detection.homography)
        ar_overlay = cv2.warpPerspective(
            corrected_overlay,
            inverse_homography,
            (original_image.shape[1], original_image.shape[0]),
        )

        # Blend with original image
        result = cv2.addWeighted(original_image, 0.7, ar_overlay, 0.3, 0)

        return result

    def _create_corrected_overlay(
        self, corrected_image: np.ndarray, size: int, scoring_results: List[List[Any]], detected_stones: List[Tuple[int, int, int]]
    ) -> np.ndarray:
        """Create overlay on corrected image"""
        overlay = np.zeros_like(corrected_image)
        grid_size = corrected_image.shape[0]
        cell_size = grid_size // (size + 1)
        offset = cell_size // 2

        # Draw territory squares
        for row in range(size):
            for col in range(size):
                loc_score = scoring_results[row][col]

                if loc_score.is_territory_for == BLACK:
                    color = (0, 0, 0)  # Black territory
                elif loc_score.is_territory_for == WHITE:
                    color = (255, 255, 255)  # White territory
                else:
                    continue  # No territory

                # Calculate cell position
                x1 = offset + col * cell_size - cell_size // 3
                y1 = offset + row * cell_size - cell_size // 3
                x2 = x1 + cell_size * 2 // 3
                y2 = y1 + cell_size * 2 // 3

                # Draw semi-transparent rectangle
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # Draw detected grid lines
        if hasattr(self, 'detected_lines'):
            for rho, theta in self.detected_lines:
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1_line = int(x0 + 1000 * (-b))
                y1_line = int(y0 + 1000 * (a))
                x2_line = int(x0 - 1000 * (-b))
                y2_line = int(y0 - 1000 * (a))
                cv2.line(overlay, (x1_line, y1_line), (x2_line, y2_line), (0, 255, 0), 2)

        # Draw detected stones as circles
        for x, y, stone_type in detected_stones:
            radius = cell_size // 4
            if stone_type == BLACK:
                color = (50, 50, 50)  # Dark gray for black stones
                cv2.circle(overlay, (x, y), radius, color, -1)
                cv2.circle(overlay, (x, y), radius, (255, 255, 255), 2)  # White border
            elif stone_type == WHITE:
                color = (200, 200, 200)  # Light gray for white stones
                cv2.circle(overlay, (x, y), radius, color, -1)
                cv2.circle(overlay, (x, y), radius, (0, 0, 0), 2)  # Black border

        return overlay

    def visualize_corrected_board(
        self, board_detection: BoardDetection, detected_stones: List[Tuple[int, int, int]]
    ) -> np.ndarray:
        """Create visualization of corrected board with stones and grid lines"""
        corrected = board_detection.corrected_image.copy()
        grid_size = board_detection.grid_size
        size = board_detection.size
        cell_size = grid_size // (size + 1)

        # Draw detected grid lines
        if hasattr(self, 'detected_lines'):
            for rho, theta in self.detected_lines:
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1_line = int(x0 + 1000 * (-b))
                y1_line = int(y0 + 1000 * (a))
                x2_line = int(x0 - 1000 * (-b))
                y2_line = int(y0 - 1000 * (a))
                cv2.line(corrected, (x1_line, y1_line), (x2_line, y2_line), (0, 255, 0), 2)

        # Draw detected stones as circles
        for x, y, stone_type in detected_stones:
            radius = cell_size // 4
            if stone_type == BLACK:
                color = (0, 0, 0)  # Black stones
                cv2.circle(corrected, (x, y), radius, color, -1)
                cv2.circle(corrected, (x, y), radius, (255, 255, 255), 3)  # White border
            elif stone_type == WHITE:
                color = (255, 255, 255)  # White stones
                cv2.circle(corrected, (x, y), radius, color, -1)
                cv2.circle(corrected, (x, y), radius, (0, 0, 0), 3)  # Black border

        return corrected

    def process_image(self, image_path: str, output_path: Optional[str] = None) -> bool:
        """Main processing function"""
        self.logger.info(f"Processing image: {image_path}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            self.logger.error(f"Could not load image: {image_path}")
            return False

        # Resize for better performance
        image = cv2.resize(image, (800, 800), interpolation=cv2.INTER_AREA)

        # Detect board
        board_detection = self.detect_board(image)
        if board_detection is None:
            return False

        # Detect stones
        stones, detected_stones = self.detect_stones(board_detection)

        # Score game
        scoring_results = self.score_game(stones)

        # Create AR overlay
        ar_result = self.create_ar_overlay(image, board_detection, scoring_results, detected_stones)

        # Save or display result
        if output_path:
            cv2.imwrite(output_path, ar_result)
            self.logger.info(f"AR result saved to: {output_path}")
            
            # Also save corrected board visualization
            corrected_vis = self.visualize_corrected_board(board_detection, detected_stones)
            corrected_output = output_path.replace('.', '_corrected.')
            cv2.imwrite(corrected_output, corrected_vis)
            self.logger.info(f"Corrected board visualization saved to: {corrected_output}")
        else:
            # Create corrected board visualization
            corrected_vis = self.visualize_corrected_board(board_detection, detected_stones)
            
            cv2.imshow("AR Go Scorer", ar_result)
            cv2.imshow("Original", image)
            cv2.imshow("Corrected Board with Stones", corrected_vis)
            cv2.imshow("Corrected Board Original", board_detection.corrected_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # Print scoring summary
        self._print_scoring_summary(stones, scoring_results)

        return True

    def _print_scoring_summary(
        self, stones: np.ndarray, scoring_results: List[List[Any]]
    ):
        """Print summary of scoring results"""
        black_territory = 0
        white_territory = 0
        black_stones = 0
        white_stones = 0

        size = len(scoring_results)

        for row in range(size):
            for col in range(size):
                stone = stones[row][col]
                territory = scoring_results[row][col].is_territory_for

                if stone == BLACK:
                    black_stones += 1
                elif stone == WHITE:
                    white_stones += 1

                if territory == BLACK:
                    black_territory += 1
                elif territory == WHITE:
                    white_territory += 1

        print("\n" + "=" * 50)
        print("SCORING SUMMARY")
        print("=" * 50)
        print(f"Board size: {size}x{size}")
        print(f"Black stones: {black_stones}")
        print(f"White stones: {white_stones}")
        print(f"Black territory: {black_territory}")
        print(f"White territory: {white_territory}")
        print(f"Black total: {black_stones + black_territory}")
        print(f"White total: {white_stones + white_territory}")
        print("=" * 50)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="AR Go Board Scorer")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("-o", "--output", help="Output image path")
    parser.add_argument("-d", "--debug", action="store_true", help="Enable debug mode")

    args = parser.parse_args()

    # Create scorer
    scorer = ARGoScorer(debug=args.debug)

    # Process image
    success = scorer.process_image(args.image, args.output)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
