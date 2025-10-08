#!/usr/bin/env python3
"""
Trajectory Loader for Constrained Space Camera Trajectories
Loads trajectories from JSON files and provides random sampling functionality.
"""

import json
import random
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import glob

class TrajectoryLoader:
    """Load and sample camera trajectories from saved JSON datasets."""
    
    def __init__(self, dataset_path: str = None):
        """
        Initialize trajectory loader.
        
        Args:
            dataset_path: Path to trajectory dataset JSON file. If None, will search for latest.
        """
        self.dataset_path = dataset_path
        self.trajectories = {}
        self.metadata = {}
        
        if dataset_path is None:
            self.dataset_path = self._find_latest_dataset()
        
        if self.dataset_path:
            self.load_dataset()
    
    def _find_latest_dataset(self) -> Optional[str]:
        """Find the most recent trajectory dataset file."""
        pattern = "constrained_trajectories/all_styles_dataset_*.json"
        files = glob.glob(pattern)
        if not files:
            print(f"No dataset files found matching pattern: {pattern}")
            return None
        
        # Sort by modification time, most recent first
        latest_file = max(files, key=lambda x: Path(x).stat().st_mtime)
        print(f"Found latest dataset: {latest_file}")
        return latest_file
    
    def load_dataset(self):
        """Load trajectory dataset from JSON file."""
        try:
            with open(self.dataset_path, 'r') as f:
                data = json.load(f)
            
            self.trajectories = data.get('trajectories', {})
            self.metadata = data.get('metadata', {})
            
            print(f"Loaded dataset from: {self.dataset_path}")
            print(f"Available styles: {list(self.trajectories.keys())}")
            print(f"Total trajectories: {sum(len(style_trajs) for style_trajs in self.trajectories.values())}")
            
        except FileNotFoundError:
            print(f"Dataset file not found: {self.dataset_path}")
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
    
    def get_available_styles(self) -> List[str]:
        """Get list of available trajectory styles."""
        return list(self.trajectories.keys())
    
    def get_style_count(self, style: str) -> int:
        """Get number of trajectories for a specific style."""
        return len(self.trajectories.get(style, []))
    
    def get_random_trajectory(self, style: str) -> Optional[Dict]:
        """
        Get a random trajectory for the specified style.
        
        Args:
            style: Trajectory style (e.g., 'push_in', 'pull_out', etc.)
            
        Returns:
            Dictionary containing trajectory data or None if style not found
        """
        if style not in self.trajectories:
            available = list(self.trajectories.keys())
            print(f"Style '{style}' not found. Available styles: {available}")
            return None
        
        style_trajectories = self.trajectories[style]
        if not style_trajectories:
            print(f"No trajectories found for style: {style}")
            return None
        
        trajectory = random.choice(style_trajectories)
        return trajectory
    
    def get_multiple_random_trajectories(self, style: str, count: int) -> List[Dict]:
        """
        Get multiple random trajectories for the specified style.
        
        Args:
            style: Trajectory style
            count: Number of trajectories to return
            
        Returns:
            List of trajectory dictionaries
        """
        if style not in self.trajectories:
            print(f"Style '{style}' not found.")
            return []
        
        style_trajectories = self.trajectories[style]
        if not style_trajectories:
            print(f"No trajectories found for style: {style}")
            return []
        
        # Sample with replacement if count > available trajectories
        selected = []
        for _ in range(count):
            selected.append(random.choice(style_trajectories))
        
        return selected
    
    def get_all_trajectories(self, style: str) -> List[Dict]:
        """Get all trajectories for a specific style."""
        return self.trajectories.get(style, [])
    
    def sample_mixed_trajectories(self, count_per_style: int) -> Dict[str, List[Dict]]:
        """
        Sample trajectories from all available styles.
        
        Args:
            count_per_style: Number of trajectories to sample per style
            
        Returns:
            Dictionary mapping style names to lists of trajectories
        """
        mixed_trajectories = {}
        
        for style in self.trajectories:
            mixed_trajectories[style] = self.get_multiple_random_trajectories(style, count_per_style)
        
        return mixed_trajectories
    
    def print_trajectory_info(self, trajectory: Dict):
        """Print detailed information about a trajectory."""
        print("\n=== Trajectory Information ===")
        print(f"Style: {trajectory.get('style', 'Unknown')}")
        print(f"Text prompt: {trajectory.get('text_prompt', 'N/A')}")
        print(f"Number of poses: {len(trajectory.get('poses', []))}")
        
        if 'metadata' in trajectory:
            metadata = trajectory['metadata']
            print(f"Generation time: {metadata.get('generation_time', 'N/A')}")
            print(f"Space constraints applied: {metadata.get('space_constrained', 'N/A')}")
        
        # Show first and last poses for reference
        poses = trajectory.get('poses', [])
        if poses:
            print(f"\nFirst pose (position): {poses[0]['position']}")
            print(f"Last pose (position): {poses[-1]['position']}")
            
            # Also show camera movement distance
            import numpy as np
            first_pos = np.array(poses[0]['position'])
            last_pos = np.array(poses[-1]['position'])
            distance = np.linalg.norm(last_pos - first_pos)
            print(f"Total movement distance: {distance:.3f}m")
    
    def export_trajectory_to_file(self, trajectory: Dict, output_path: str):
        """Export a single trajectory to a JSON file."""
        try:
            with open(output_path, 'w') as f:
                json.dump(trajectory, f, indent=2)
            print(f"Trajectory exported to: {output_path}")
        except Exception as e:
            print(f"Error exporting trajectory: {e}")
    
    def get_trajectory_statistics(self) -> Dict:
        """Get statistics about the loaded trajectories."""
        stats = {
            'total_styles': len(self.trajectories),
            'style_counts': {},
            'total_trajectories': 0,
            'metadata': self.metadata
        }
        
        for style, trajectories in self.trajectories.items():
            count = len(trajectories)
            stats['style_counts'][style] = count
            stats['total_trajectories'] += count
        
        return stats

def main():
    parser = argparse.ArgumentParser(description="Load and sample camera trajectories")
    parser.add_argument('--dataset', type=str, help='Path to trajectory dataset JSON file')
    parser.add_argument('--style', type=str, 
                       choices=['push_in', 'pull_out', 'pan', 'tracking', 'follow', 'orbit', 'angle', 'complex'],
                       help='Trajectory style to sample')
    parser.add_argument('--count', type=int, default=1, help='Number of trajectories to sample')
    parser.add_argument('--export', type=str, help='Export sampled trajectory to file')
    parser.add_argument('--stats', action='store_true', help='Show dataset statistics')
    parser.add_argument('--list-styles', action='store_true', help='List available styles')
    
    args = parser.parse_args()
    
    # Initialize loader
    loader = TrajectoryLoader(args.dataset)
    
    if not loader.trajectories:
        print("No trajectories loaded. Make sure dataset file exists.")
        return
    
    # Show statistics
    if args.stats:
        stats = loader.get_trajectory_statistics()
        print("\n=== Dataset Statistics ===")
        print(f"Total styles: {stats['total_styles']}")
        print(f"Total trajectories: {stats['total_trajectories']}")
        print("\nTrajectories per style:")
        for style, count in stats['style_counts'].items():
            print(f"  {style}: {count}")
        
        if stats['metadata']:
            print(f"\nGeneration constraints:")
            for key, value in stats['metadata'].items():
                print(f"  {key}: {value}")
    
    # List available styles
    if args.list_styles:
        styles = loader.get_available_styles()
        print(f"\nAvailable styles: {', '.join(styles)}")
    
    # Sample trajectories
    if args.style:
        print(f"\n=== Sampling {args.count} trajectory(ies) for style: {args.style} ===")
        
        if args.count == 1:
            trajectory = loader.get_random_trajectory(args.style)
            if trajectory:
                loader.print_trajectory_info(trajectory)
                
                if args.export:
                    loader.export_trajectory_to_file(trajectory, args.export)
        else:
            trajectories = loader.get_multiple_random_trajectories(args.style, args.count)
            print(f"Sampled {len(trajectories)} trajectories:")
            
            for i, trajectory in enumerate(trajectories, 1):
                print(f"\n--- Trajectory {i} ---")
                print(f"Text prompt: {trajectory.get('text_prompt', 'N/A')}")
                print(f"Poses: {len(trajectory.get('poses', []))}")
    
    # If no specific action requested, show overview
    if not any([args.stats, args.list_styles, args.style]):
        print("\nDataset loaded successfully. Use --help for available options.")
        print("Quick stats:")
        stats = loader.get_trajectory_statistics()
        print(f"  Styles: {stats['total_styles']}")
        print(f"  Total trajectories: {stats['total_trajectories']}")

if __name__ == "__main__":
    main()
