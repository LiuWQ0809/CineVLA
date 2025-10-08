#!/usr/bin/env python3
"""
Trajectory Visualization and Validation Tool
Visualizes camera trajectories and validates spatial constraints.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
from pathlib import Path
from trajectory_loader import TrajectoryLoader
from typing import List, Dict, Tuple, Optional

class TrajectoryVisualizer:
    """Visualize and validate camera trajectories."""
    
    def __init__(self, constraint_radius: float = 0.5, center: List[float] = [0, 0, 0]):
        """
        Initialize visualizer with spatial constraints.
        
        Args:
            constraint_radius: Maximum allowed radius from center
            center: Center position [x, y, z]
        """
        self.constraint_radius = constraint_radius
        self.center = np.array(center)
        
    def extract_positions(self, trajectory: Dict) -> np.ndarray:
        """Extract position data from trajectory."""
        poses = trajectory.get('poses', [])
        positions = []
        
        for pose in poses:
            if 'position' in pose:
                positions.append(pose['position'])
            elif 'translation' in pose:  # Fallback for different formats
                positions.append(pose['translation'])
        
        return np.array(positions)
    
    def validate_constraints(self, trajectory: Dict) -> Dict:
        """
        Validate trajectory against spatial constraints.
        
        Returns:
            Dictionary with validation results
        """
        positions = self.extract_positions(trajectory)
        
        if len(positions) == 0:
            return {
                'valid': False,
                'error': 'No position data found',
                'max_distance': 0,
                'violations': 0,
                'violation_percentage': 0
            }
        
        # Calculate distances from center
        distances = np.linalg.norm(positions - self.center, axis=1)
        
        # Check hemisphere constraint (forward only, z >= 0)
        forward_violations = np.sum(positions[:, 2] < 0)
        
        # Check radius constraint
        radius_violations = np.sum(distances > self.constraint_radius)
        
        total_violations = forward_violations + radius_violations
        violation_percentage = (total_violations / len(positions)) * 100
        
        validation_result = {
            'valid': total_violations == 0,
            'max_distance': float(np.max(distances)),
            'avg_distance': float(np.mean(distances)),
            'radius_violations': int(radius_violations),
            'forward_violations': int(forward_violations),
            'total_violations': int(total_violations),
            'violation_percentage': float(violation_percentage),
            'total_poses': len(positions),
            'constraint_radius': self.constraint_radius
        }
        
        return validation_result
    
    def plot_trajectory_3d(self, trajectory: Dict, title: str = None, show_constraints: bool = True):
        """
        Plot trajectory in 3D space.
        
        Args:
            trajectory: Trajectory data
            title: Plot title
            show_constraints: Whether to show constraint boundaries
        """
        positions = self.extract_positions(trajectory)
        
        if len(positions) == 0:
            print("No position data to plot")
            return
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot trajectory path
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
                'b-', linewidth=2, label='Camera path')
        
        # Mark start and end points
        ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
                  c='green', s=100, marker='o', label='Start')
        ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
                  c='red', s=100, marker='s', label='End')
        
        # Show constraint boundaries if requested
        if show_constraints:
            # Draw hemisphere boundary (forward only)
            u = np.linspace(0, np.pi, 50)  # Only upper hemisphere
            v = np.linspace(0, 2 * np.pi, 50)
            x_sphere = self.constraint_radius * np.outer(np.sin(u), np.cos(v)) + self.center[0]
            y_sphere = self.constraint_radius * np.outer(np.sin(u), np.sin(v)) + self.center[1]
            z_sphere = self.constraint_radius * np.outer(np.cos(u), np.ones(np.size(v))) + self.center[2]
            
            # Only show forward hemisphere (z >= center_z)
            forward_mask = z_sphere >= self.center[2]
            x_sphere[~forward_mask] = np.nan
            y_sphere[~forward_mask] = np.nan
            z_sphere[~forward_mask] = np.nan
            
            ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.2, color='gray', label='Constraint boundary')
            
            # Draw center point
            ax.scatter(self.center[0], self.center[1], self.center[2], 
                      c='black', s=50, marker='x', label='Center')
        
        # Validate and color violations
        validation = self.validate_constraints(trajectory)
        if not validation['valid']:
            # Highlight violation points
            distances = np.linalg.norm(positions - self.center, axis=1)
            violation_mask = (distances > self.constraint_radius) | (positions[:, 2] < self.center[2])
            
            if np.any(violation_mask):
                violation_positions = positions[violation_mask]
                ax.scatter(violation_positions[:, 0], violation_positions[:, 1], violation_positions[:, 2], 
                          c='red', s=30, marker='x', label='Violations', alpha=0.7)
        
        # Set labels and title
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        
        if title is None:
            title = f"Camera Trajectory - {trajectory.get('style', 'Unknown')} Style"
        ax.set_title(title)
        
        ax.legend()
        
        # Set equal aspect ratio
        max_range = self.constraint_radius * 1.2
        ax.set_xlim([self.center[0] - max_range, self.center[0] + max_range])
        ax.set_ylim([self.center[1] - max_range, self.center[1] + max_range])
        ax.set_zlim([self.center[2] - 0.1, self.center[2] + max_range])
        
        plt.tight_layout()
        return fig, ax
    
    def plot_trajectory_2d_views(self, trajectory: Dict, title: str = None):
        """Plot trajectory in 2D views (XY, XZ, YZ)."""
        positions = self.extract_positions(trajectory)
        
        if len(positions) == 0:
            print("No position data to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # XY view (top view)
        ax = axes[0, 0]
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2)
        ax.scatter(positions[0, 0], positions[0, 1], c='green', s=100, marker='o', label='Start')
        ax.scatter(positions[-1, 0], positions[-1, 1], c='red', s=100, marker='s', label='End')
        
        # Draw constraint circle
        theta = np.linspace(0, 2*np.pi, 100)
        circle_x = self.constraint_radius * np.cos(theta) + self.center[0]
        circle_y = self.constraint_radius * np.sin(theta) + self.center[1]
        ax.plot(circle_x, circle_y, 'r--', alpha=0.5, label='Constraint')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Top View (XY)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal')
        
        # XZ view (side view)
        ax = axes[0, 1]
        ax.plot(positions[:, 0], positions[:, 2], 'b-', linewidth=2)
        ax.scatter(positions[0, 0], positions[0, 2], c='green', s=100, marker='o')
        ax.scatter(positions[-1, 0], positions[-1, 2], c='red', s=100, marker='s')
        
        # Draw constraint semicircle (forward hemisphere)
        theta = np.linspace(0, np.pi, 50)
        semi_x = self.constraint_radius * np.cos(theta) + self.center[0]
        semi_z = self.constraint_radius * np.sin(theta) + self.center[2]
        ax.plot(semi_x, semi_z, 'r--', alpha=0.5, label='Constraint')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.set_title('Side View (XZ)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # YZ view (side view)
        ax = axes[1, 0]
        ax.plot(positions[:, 1], positions[:, 2], 'b-', linewidth=2)
        ax.scatter(positions[0, 1], positions[0, 2], c='green', s=100, marker='o')
        ax.scatter(positions[-1, 1], positions[-1, 2], c='red', s=100, marker='s')
        
        # Draw constraint semicircle
        theta = np.linspace(0, np.pi, 50)
        semi_y = self.constraint_radius * np.cos(theta) + self.center[1]
        semi_z = self.constraint_radius * np.sin(theta) + self.center[2]
        ax.plot(semi_y, semi_z, 'r--', alpha=0.5, label='Constraint')
        
        ax.set_xlabel('Y (m)')
        ax.set_ylabel('Z (m)')
        ax.set_title('Side View (YZ)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # Distance over time
        ax = axes[1, 1]
        distances = np.linalg.norm(positions - self.center, axis=1)
        frames = np.arange(len(distances))
        ax.plot(frames, distances, 'b-', linewidth=2, label='Distance from center')
        ax.axhline(y=self.constraint_radius, color='r', linestyle='--', alpha=0.5, label='Max radius')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Distance (m)')
        ax.set_title('Distance from Center')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if title is None:
            title = f"Trajectory Analysis - {trajectory.get('style', 'Unknown')} Style"
        fig.suptitle(title, fontsize=14)
        
        plt.tight_layout()
        return fig, axes
    
    def validate_dataset(self, dataset_path: str) -> Dict:
        """Validate entire dataset and return summary statistics."""
        loader = TrajectoryLoader(dataset_path)
        
        if not loader.trajectories:
            return {'error': 'Failed to load dataset'}
        
        validation_summary = {
            'total_trajectories': 0,
            'valid_trajectories': 0,
            'invalid_trajectories': 0,
            'style_validation': {},
            'overall_stats': {
                'max_distance': 0,
                'avg_distance': 0,
                'total_violations': 0
            }
        }
        
        all_distances = []
        total_violations = 0
        
        for style, trajectories in loader.trajectories.items():
            style_stats = {
                'total': len(trajectories),
                'valid': 0,
                'invalid': 0,
                'violations': 0,
                'max_distance': 0,
                'avg_distance': 0
            }
            
            style_distances = []
            
            for trajectory in trajectories:
                validation = self.validate_constraints(trajectory)
                
                if validation['valid']:
                    style_stats['valid'] += 1
                    validation_summary['valid_trajectories'] += 1
                else:
                    style_stats['invalid'] += 1
                    validation_summary['invalid_trajectories'] += 1
                
                style_stats['violations'] += validation['total_violations']
                total_violations += validation['total_violations']
                
                style_distances.append(validation['avg_distance'])
                all_distances.append(validation['avg_distance'])
                
                style_stats['max_distance'] = max(style_stats['max_distance'], validation['max_distance'])
            
            if style_distances:
                style_stats['avg_distance'] = np.mean(style_distances)
            
            validation_summary['style_validation'][style] = style_stats
            validation_summary['total_trajectories'] += len(trajectories)
        
        # Overall statistics
        if all_distances:
            validation_summary['overall_stats']['max_distance'] = max(all_distances)
            validation_summary['overall_stats']['avg_distance'] = np.mean(all_distances)
        validation_summary['overall_stats']['total_violations'] = total_violations
        
        return validation_summary
    
    def print_validation_summary(self, summary: Dict):
        """Print formatted validation summary."""
        if 'error' in summary:
            print(f"Error: {summary['error']}")
            return
        
        print("\n=== Dataset Validation Summary ===")
        print(f"Total trajectories: {summary['total_trajectories']}")
        print(f"Valid trajectories: {summary['valid_trajectories']}")
        print(f"Invalid trajectories: {summary['invalid_trajectories']}")
        print(f"Success rate: {summary['valid_trajectories']/summary['total_trajectories']*100:.1f}%")
        
        print(f"\nOverall Statistics:")
        stats = summary['overall_stats']
        print(f"  Max distance from center: {stats['max_distance']:.3f}m")
        print(f"  Average distance: {stats['avg_distance']:.3f}m")
        print(f"  Total constraint violations: {stats['total_violations']}")
        
        print(f"\nPer-Style Validation:")
        for style, style_stats in summary['style_validation'].items():
            success_rate = style_stats['valid'] / style_stats['total'] * 100 if style_stats['total'] > 0 else 0
            print(f"  {style}:")
            print(f"    Valid: {style_stats['valid']}/{style_stats['total']} ({success_rate:.1f}%)")
            print(f"    Violations: {style_stats['violations']}")
            print(f"    Max distance: {style_stats['max_distance']:.3f}m")
            print(f"    Avg distance: {style_stats['avg_distance']:.3f}m")

def main():
    parser = argparse.ArgumentParser(description="Visualize and validate camera trajectories")
    parser.add_argument('--dataset', type=str, help='Path to trajectory dataset JSON file')
    parser.add_argument('--style', type=str, help='Trajectory style to visualize')
    parser.add_argument('--trajectory-id', type=int, help='Specific trajectory ID to visualize')
    parser.add_argument('--validate-all', action='store_true', help='Validate entire dataset')
    parser.add_argument('--plot-3d', action='store_true', help='Show 3D plot')
    parser.add_argument('--plot-2d', action='store_true', help='Show 2D analysis plots')
    parser.add_argument('--radius', type=float, default=0.5, help='Constraint radius (default: 0.5m)')
    parser.add_argument('--save-plots', type=str, help='Directory to save plots')
    
    args = parser.parse_args()
    
    # Initialize visualizer
    visualizer = TrajectoryVisualizer(constraint_radius=args.radius)
    
    # Validate entire dataset
    if args.validate_all:
        dataset_path = args.dataset
        if dataset_path is None:
            # Find latest dataset
            loader = TrajectoryLoader()
            dataset_path = loader.dataset_path
        
        if dataset_path:
            print(f"Validating dataset: {dataset_path}")
            summary = visualizer.validate_dataset(dataset_path)
            visualizer.print_validation_summary(summary)
        else:
            print("No dataset found to validate")
        return
    
    # Load trajectory for visualization
    loader = TrajectoryLoader(args.dataset)
    
    if not loader.trajectories:
        print("No trajectories loaded")
        return
    
    # Select trajectory to visualize
    trajectory = None
    if args.style:
        if args.trajectory_id is not None:
            trajectories = loader.get_all_trajectories(args.style)
            if 0 <= args.trajectory_id < len(trajectories):
                trajectory = trajectories[args.trajectory_id]
            else:
                print(f"Trajectory ID {args.trajectory_id} not found for style {args.style}")
                return
        else:
            trajectory = loader.get_random_trajectory(args.style)
    else:
        # Pick a random trajectory from any style
        all_styles = list(loader.trajectories.keys())
        random_style = np.random.choice(all_styles)
        trajectory = loader.get_random_trajectory(random_style)
    
    if trajectory is None:
        print("No trajectory selected for visualization")
        return
    
    # Validate selected trajectory
    validation = visualizer.validate_constraints(trajectory)
    print(f"\n=== Trajectory Validation ===")
    print(f"Style: {trajectory.get('style', 'Unknown')}")
    print(f"Text prompt: {trajectory.get('text_prompt', 'N/A')}")
    print(f"Valid: {validation['valid']}")
    print(f"Max distance: {validation['max_distance']:.3f}m")
    print(f"Average distance: {validation['avg_distance']:.3f}m")
    print(f"Total violations: {validation['total_violations']}/{validation['total_poses']}")
    if validation['total_violations'] > 0:
        print(f"Radius violations: {validation['radius_violations']}")
        print(f"Forward hemisphere violations: {validation['forward_violations']}")
    
    # Generate plots
    plots_saved = []
    
    if args.plot_3d:
        fig, ax = visualizer.plot_trajectory_3d(trajectory)
        if args.save_plots:
            Path(args.save_plots).mkdir(parents=True, exist_ok=True)
            filename = f"{args.save_plots}/trajectory_3d_{trajectory.get('style', 'unknown')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plots_saved.append(filename)
        else:
            plt.show()
    
    if args.plot_2d:
        fig, axes = visualizer.plot_trajectory_2d_views(trajectory)
        if args.save_plots:
            Path(args.save_plots).mkdir(parents=True, exist_ok=True)
            filename = f"{args.save_plots}/trajectory_2d_{trajectory.get('style', 'unknown')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plots_saved.append(filename)
        else:
            plt.show()
    
    if plots_saved:
        print(f"\nPlots saved to: {', '.join(plots_saved)}")
    
    # Show plots if not saving
    if not args.save_plots and (args.plot_3d or args.plot_2d):
        plt.show()

if __name__ == "__main__":
    main()