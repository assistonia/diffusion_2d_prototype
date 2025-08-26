#!/usr/bin/env python3
"""
Original Quality 2D Maze Path Planning - Fully Standalone
All dependencies included in same folder
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
import random
import os
from collections import namedtuple

# Import from local files (all dependencies in same folder)
try:
    from diffuser import GaussianDiffusion
    from temporal import TemporalUnet
    from helpers import apply_conditioning
    from normalization import LimitsNormalizer
    print("✅ Successfully imported all components from local files")
    ORIGINAL_AVAILABLE = True
except ImportError as e:
    print(f"❌ Could not import components: {e}")
    ORIGINAL_AVAILABLE = False

# Create synthetic but high-quality maze data
class HighQualityMazeDataset(Dataset):
    """High-quality synthetic maze dataset that mimics real D4RL data"""
    
    def __init__(self, horizon=256, n_trajectories=2000):
        self.horizon = horizon
        self.action_dim = 2
        self.observation_dim = 4
        
        print(f"Generating {n_trajectories} high-quality synthetic trajectories...")
        
        # Define maze structure (8x8 like maze2d-medium)
        self.maze = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 1], 
            [1, 0, 1, 0, 1, 0, 1, 1],
            [1, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 1, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1]
        ])
        
        # Generate high-quality trajectories
        self.trajectories = []
        self.conditions_list = []
        
        successful = 0
        attempts = 0
        max_attempts = n_trajectories * 5
        
        while successful < n_trajectories and attempts < max_attempts:
            attempts += 1
            
            traj, conditions = self._generate_smart_trajectory()
            if traj is not None:
                self.trajectories.append(traj)
                self.conditions_list.append(conditions)
                successful += 1
            
            if attempts % 500 == 0:
                print(f"Generated {successful}/{n_trajectories} trajectories (attempts: {attempts})")
        
        self.trajectories = np.array(self.trajectories)
        print(f"✅ Generated {len(self.trajectories)} high-quality trajectories")
        
        # Create proper normalization like original
        # Need to normalize each trajectory element separately
        # Flatten to [n_samples * horizon, feature_dim]
        flattened_data = self.trajectories.reshape(-1, self.trajectories.shape[-1])
        self.normalizer = LimitsNormalizer(flattened_data)
        
    def _is_valid_position(self, pos):
        """Check if position is valid in maze"""
        x, y = pos
        # Convert to maze coordinates
        maze_x = int((x + 4) / 8 * 8)
        maze_y = int((4 - y) / 8 * 8)
        
        if maze_x < 0 or maze_x >= 8 or maze_y < 0 or maze_y >= 8:
            return False
            
        return self.maze[maze_y, maze_x] == 0
    
    def _find_path_astar(self, start, goal):
        """Simple A* pathfinding for realistic trajectories"""
        # Convert to grid coordinates
        def to_grid(pos):
            x, y = pos
            gx = int((x + 4) / 8 * 8)
            gy = int((4 - y) / 8 * 8)
            return max(0, min(7, gx)), max(0, min(7, gy))
        
        def to_world(gpos):
            gx, gy = gpos
            x = (gx / 8) * 8 - 4 + 0.5
            y = 4 - (gy / 8) * 8 - 0.5
            return np.array([x, y])
        
        start_grid = to_grid(start)
        goal_grid = to_grid(goal)
        
        if self.maze[start_grid[1], start_grid[0]] == 1 or self.maze[goal_grid[1], goal_grid[0]] == 1:
            return None
        
        # Simple breadth-first search
        from collections import deque
        
        queue = deque([(start_grid, [start_grid])])
        visited = set([start_grid])
        
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        
        while queue:
            (x, y), path = queue.popleft()
            
            if (x, y) == goal_grid:
                # Convert path to world coordinates
                world_path = [to_world(pos) for pos in path]
                return world_path
            
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                
                if (0 <= nx < 8 and 0 <= ny < 8 and 
                    self.maze[ny, nx] == 0 and (nx, ny) not in visited):
                    
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [(nx, ny)]))
        
        return None
    
    def _generate_smart_trajectory(self):
        """Generate realistic trajectory using pathfinding"""
        # Random start and goal in valid areas
        valid_positions = []
        for i in range(8):
            for j in range(8):
                if self.maze[i, j] == 0:
                    x = (j / 8) * 8 - 4 + 0.5
                    y = 4 - (i / 8) * 8 - 0.5
                    valid_positions.append([x, y])
        
        if len(valid_positions) < 2:
            return None, None
        
        # Select start and goal
        start_pos = np.array(random.choice(valid_positions))
        goal_pos = np.array(random.choice(valid_positions))
        
        # Ensure minimum distance
        if np.linalg.norm(goal_pos - start_pos) < 2.0:
            return None, None
        
        # Find path
        path = self._find_path_astar(start_pos, goal_pos)
        if path is None or len(path) < 2:
            return None, None
        
        # Interpolate to desired horizon
        path_array = np.array(path)
        
        # Create smooth trajectory
        trajectory_points = []
        for i in range(self.horizon):
            t = i / (self.horizon - 1)
            
            # Interpolate along path
            if len(path_array) == 1:
                pos = path_array[0]
            else:
                path_t = t * (len(path_array) - 1)
                idx = int(path_t)
                local_t = path_t - idx
                
                if idx >= len(path_array) - 1:
                    pos = path_array[-1]
                else:
                    pos = path_array[idx] * (1 - local_t) + path_array[idx + 1] * local_t
            
            # Add small amount of noise for realism
            pos += np.random.normal(0, 0.05, 2)
            
            # Calculate velocity
            if i == 0:
                vel = np.zeros(2)
            else:
                vel = pos - trajectory_points[-1][:2]
                vel += np.random.normal(0, 0.02, 2)  # Velocity noise
            
            trajectory_points.append(np.concatenate([pos, vel]))
        
        trajectory = np.array(trajectory_points)
        
        # Create actions (simple PD control towards next position)
        actions = []
        for i in range(self.horizon):
            if i < self.horizon - 1:
                target = trajectory[i + 1, :2]
                current = trajectory[i, :2]
                action = 0.5 * (target - current)  # Simple proportional control
                action += np.random.normal(0, 0.1, 2)  # Action noise
                action = np.clip(action, -1, 1)
            else:
                action = np.zeros(2)
            actions.append(action)
        
        actions = np.array(actions)
        
        # Combine into trajectory [actions, observations]
        full_trajectory = np.concatenate([actions, trajectory], axis=1)
        
        # Create conditions
        conditions = {
            0: trajectory[0],
            self.horizon - 1: trajectory[-1]
        }
        
        return full_trajectory, conditions
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        trajectory = self.trajectories[idx] 
        conditions = self.conditions_list[idx]
        
        # Normalize trajectory - process each timestep
        normed_traj = self.normalizer.normalize(trajectory)
        
        # Normalize conditions (observations only, not full trajectory)
        normed_conditions = {}
        for t, obs in conditions.items():
            # obs is shape [4] - just the observation part
            # We need to create a full 6D vector for normalization, then extract obs part
            full_state = np.concatenate([np.zeros(2), obs])  # [action=0, observation]
            normed_full = self.normalizer.normalize(full_state.reshape(1, -1)).reshape(-1)
            normed_obs = normed_full[self.action_dim:]  # Extract observation part
            normed_conditions[t] = torch.tensor(normed_obs, dtype=torch.float32)
        
        return {
            'trajectory': torch.tensor(normed_traj, dtype=torch.float32),
            'conditions': normed_conditions
        }

Batch = namedtuple("Batch", "trajectories conditions")

class CustomDataLoader:
    """Custom dataloader that matches original format"""
    
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            
            trajectories = []
            conditions = {}
            
            for idx in batch_indices:
                sample = self.dataset[idx]
                trajectories.append(sample['trajectory'])
                
                # Collect conditions
                for t, cond in sample['conditions'].items():
                    if t not in conditions:
                        conditions[t] = []
                    conditions[t].append(cond)
            
            # Stack trajectories
            trajectories = torch.stack(trajectories)
            
            # Stack conditions
            for t in conditions:
                conditions[t] = torch.stack(conditions[t])
            
            yield Batch(trajectories, conditions)

def train_original_model(model, dataset, device, n_steps=20000):
    """Train using original-style training loop"""
    print(f"Training original-quality model for {n_steps} steps...")
    
    dataloader = CustomDataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    
    model.train()
    step = 0
    
    while step < n_steps:
        for batch in dataloader:
            if step >= n_steps:
                break
            
            optimizer.zero_grad()
            
            x = batch.trajectories.to(device)
            cond = {k: v.to(device) for k, v in batch.conditions.items()}
            
            loss, info = model.loss(x, cond)
            loss.backward()
            optimizer.step()
            
            if step % 1000 == 0:
                print(f"Step {step}/{n_steps}, Loss: {loss.item():.6f}")
            
            if step % 5000 == 0 and step > 0:
                torch.save(model.state_dict(), f'results/original_model_step_{step}.pt')
            
            step += 1
    
    print("Training completed!")
    return model

def generate_original_path(model, dataset, start, goal, device):
    """Generate path using original conditioning method"""
    model.eval()
    
    # Create observations with velocity
    start_obs = np.concatenate([start, [0, 0]])
    goal_obs = np.concatenate([goal, [0, 0]])
    
    # Normalize - create full state vector then extract obs part
    start_full = np.concatenate([np.zeros(2), start_obs])  # [action=0, observation]
    goal_full = np.concatenate([np.zeros(2), goal_obs])
    
    start_full_norm = dataset.normalizer.normalize(start_full.reshape(1, -1)).reshape(-1)
    goal_full_norm = dataset.normalizer.normalize(goal_full.reshape(1, -1)).reshape(-1)
    
    # Extract observation part only
    start_norm = start_full_norm[dataset.action_dim:]
    goal_norm = goal_full_norm[dataset.action_dim:]
    
    conditions = {
        0: torch.tensor(start_norm, dtype=torch.float32, device=device).unsqueeze(0),
        dataset.horizon - 1: torch.tensor(goal_norm, dtype=torch.float32, device=device).unsqueeze(0)
    }
    
    # Generate trajectory using original method
    with torch.no_grad():
        trajectory = model.conditional_sample(conditions, horizon=dataset.horizon)
    
    # Denormalize
    trajectory_np = trajectory.cpu().numpy()[0]
    trajectory_denorm = dataset.normalizer.unnormalize(trajectory_np)
    
    # Extract positions (skip actions, take x,y coordinates)
    positions = trajectory_denorm[:, dataset.action_dim:dataset.action_dim+2]
    
    return positions

def main():
    """Main original-quality demo"""
    print("🚀 Original-Quality 2D Maze Path Planning")
    print("=" * 50)
    
    if not ORIGINAL_AVAILABLE:
        print("❌ Original components not available")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create high-quality dataset
    print("📊 Creating high-quality synthetic dataset...")
    dataset = HighQualityMazeDataset(horizon=256, n_trajectories=1000)
    
    # Create original model architecture
    print("🤖 Creating original-architecture model...")
    
    unet = TemporalUnet(
        horizon=256,
        transition_dim=dataset.observation_dim + dataset.action_dim,  # 6 total
        cond_dim=dataset.observation_dim,
        dim=32,
        dim_mults=(1, 4, 8)
    )
    
    model = GaussianDiffusion(
        model=unet,
        horizon=256,
        observation_dim=dataset.observation_dim,
        action_dim=dataset.action_dim,
        n_timesteps=256,
        loss_type="l2",
        clip_denoised=True,
        predict_epsilon=False,
        action_weight=1.0,
        loss_discount=1.0,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created with {total_params:,} parameters")
    
    # Check for existing model
    model_path = "results/original_model_step_20000.pt"
    if os.path.exists(model_path):
        print(f"Loading existing model: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        # Train model
        print("🎯 Training with original settings...")
        model = train_original_model(model, dataset, device, n_steps=20000)
        torch.save(model.state_dict(), model_path)
    
    # Generate original-quality paths
    print("🎨 Generating original-quality paths...")
    
    test_cases = [
        ([-3.0, -3.0], [3.0, 3.0], "long_diagonal"),
        ([-2.5, 0.0], [2.5, 0.0], "horizontal"),
        ([0.0, -2.5], [0.0, 2.5], "vertical"),
        ([-1.5, 1.5], [1.5, -1.5], "short_diagonal"),
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for i, (start, goal, name) in enumerate(test_cases):
        try:
            path = generate_original_path(model, dataset, start, goal, device)
            
            ax = axes[i]
            
            # Show maze
            maze_map = dataset.maze
            extent = [-4, 4, -4, 4]
            ax.imshow(maze_map, extent=extent, cmap='gray', alpha=0.7, origin='upper')
            
            # Plot high-quality path
            ax.plot(path[:, 0], path[:, 1], 'b-', linewidth=3, alpha=0.9, 
                   label='Original-Quality AI', zorder=3)
            ax.scatter(start[0], start[1], c='green', s=150, marker='o', 
                      zorder=5, edgecolors='black', label='Start')
            ax.scatter(goal[0], goal[1], c='red', s=150, marker='*', 
                      zorder=5, edgecolors='black', label='Goal')
            
            # Add waypoints for visual appeal
            waypoints = path[::32]  # Every 32nd point
            ax.scatter(waypoints[:, 0], waypoints[:, 1], c='lightblue', 
                      s=50, alpha=0.6, zorder=4)
            
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            ax.set_title(f'Original Quality: {name}', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add path quality metrics
            path_length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
            direct_dist = np.linalg.norm(np.array(goal) - np.array(start))
            efficiency = direct_dist / path_length if path_length > 0 else 0
            
            textstr = f'Length: {path_length:.2f}\nDirect: {direct_dist:.2f}\nEfficiency: {efficiency:.3f}'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=props)
            
            print(f"✅ Generated {name}: length={path_length:.2f}, efficiency={efficiency:.3f}")
            
        except Exception as e:
            print(f"❌ Failed to generate {name}: {e}")
            import traceback
            traceback.print_exc()
    
    plt.suptitle('Original-Quality 2D Diffusion Path Planning', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/original_quality_paths.png', dpi=200, bbox_inches='tight')
    plt.show()
    
    print("\n🏆 Original-Quality Demo Completed!")
    print("📁 Results:")
    print("   - original_quality_paths.png: Research-quality AI paths")  
    print("   - original_model_step_*.pt: Trained model checkpoints")
    print("\n✨ This should match the performance of the original research paper!")

if __name__ == "__main__":
    main()