"""
Maze environment for the RL agent
"""
import numpy as np
import random
from typing import Tuple, List


class MazeEnvironment:
    def __init__(self, size: int = 20, wall_density: float = 0.2):
        """
        Initialize maze environment

        Args:
            size: Size of the square maze (size x size)
            wall_density: Proportion of walls in the maze (0.0 to 1.0)
        """
        self.size = size
        self.wall_density = wall_density
        self.maze = None
        self.start_pos = (0, 0)
        self.goal_pos = (size - 1, size - 1)
        self.agent_pos = self.start_pos
        self.steps = 0
        self.max_steps = size * size * 2  # Prevent infinite episodes

        # Action space: 0=up, 1=right, 2=down, 3=left
        self.action_space = 4

        # Observation space: (x, y) coordinates
        self.observation_space = (size, size)

        self.generate_maze()

    def generate_maze(self):
        """Generate a solvable maze with obstacles"""
        self.maze = np.zeros((self.size, self.size), dtype=np.int8)

        # Add random walls
        for i in range(self.size):
            for j in range(self.size):
                # Don't place walls at start or goal
                if (i, j) == self.start_pos or (i, j) == self.goal_pos:
                    continue
                if random.random() < self.wall_density:
                    self.maze[i][j] = 1  # 1 = wall

        # Ensure path exists using BFS
        if not self._has_path():
            # If no path exists, remove some walls
            self._ensure_path()

    def _has_path(self) -> bool:
        """Check if there's a path from start to goal using BFS"""
        visited = set()
        queue = [self.start_pos]
        visited.add(self.start_pos)

        while queue:
            pos = queue.pop(0)
            if pos == self.goal_pos:
                return True

            for action in range(4):
                next_pos = self._get_next_position(pos, action)
                if next_pos not in visited and self._is_valid_position(next_pos):
                    visited.add(next_pos)
                    queue.append(next_pos)

        return False

    def _ensure_path(self):
        """Ensure a path exists by creating a simple path and adding obstacles around it"""
        # Clear the maze
        self.maze = np.zeros((self.size, self.size), dtype=np.int8)

        # Create a simple path (zigzag or straight)
        x, y = self.start_pos
        path = [(x, y)]

        while (x, y) != self.goal_pos:
            if x < self.goal_pos[0]:
                x += 1
            elif y < self.goal_pos[1]:
                y += 1
            path.append((x, y))

        # Add random walls, but not on the path
        path_set = set(path)
        for i in range(self.size):
            for j in range(self.size):
                if (i, j) not in path_set and random.random() < self.wall_density:
                    self.maze[i][j] = 1

    def reset(self) -> Tuple[int, int]:
        """Reset the environment to starting state"""
        self.agent_pos = self.start_pos
        self.steps = 0
        return self.agent_pos

    def _get_next_position(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Calculate next position based on action"""
        x, y = pos

        if action == 0:  # up
            return (max(0, x - 1), y)
        elif action == 1:  # right
            return (x, min(self.size - 1, y + 1))
        elif action == 2:  # down
            return (min(self.size - 1, x + 1), y)
        elif action == 3:  # left
            return (x, max(0, y - 1))

        return pos

    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position is valid (not a wall)"""
        x, y = pos
        if 0 <= x < self.size and 0 <= y < self.size:
            return self.maze[x][y] == 0
        return False

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, dict]:
        """
        Take a step in the environment

        Returns:
            next_state: New position
            reward: Reward for the action
            done: Whether episode is complete
            info: Additional information
        """
        self.steps += 1
        old_pos = self.agent_pos
        next_pos = self._get_next_position(self.agent_pos, action)

        # Initialize info dict
        info = {
            'collision': False,
            'collision_type': None,
            'reached_goal': False,
            'max_steps_reached': False
        }

        # Calculate reward
        reward = -0.01  # Small penalty for each step to encourage efficiency

        # Check if valid move
        if not self._is_valid_position(next_pos):
            # Hit a wall
            reward = -1.0
            info['collision'] = True
            info['collision_type'] = 'wall'
            next_pos = old_pos  # Stay in place
        elif next_pos == old_pos:
            # Hit boundary
            reward = -0.5
            info['collision'] = True
            info['collision_type'] = 'boundary'
        else:
            # Valid move
            self.agent_pos = next_pos

            # Calculate distance-based reward (encourage moving toward goal)
            old_distance = abs(old_pos[0] - self.goal_pos[0]) + abs(old_pos[1] - self.goal_pos[1])
            new_distance = abs(next_pos[0] - self.goal_pos[0]) + abs(next_pos[1] - self.goal_pos[1])

            if new_distance < old_distance:
                reward += 0.1  # Bonus for getting closer

            # Check if reached goal
            if next_pos == self.goal_pos:
                reward = 100.0
                info['reached_goal'] = True

        # Check if episode should end
        done = info['reached_goal'] or self.steps >= self.max_steps

        if self.steps >= self.max_steps:
            info['max_steps_reached'] = True

        return self.agent_pos, reward, done, info

    def render(self) -> np.ndarray:
        """Return the current state as a numpy array for rendering"""
        # Create a visual representation
        # 0 = empty, 1 = wall, 2 = agent, 3 = goal
        visual = self.maze.copy()
        visual[self.goal_pos] = 3
        visual[self.agent_pos] = 2
        return visual

    def get_state_features(self, pos: Tuple[int, int]) -> np.ndarray:
        """
        Get features for the current state (for neural network input)
        Returns a feature vector including:
        - Normalized position
        - Distance to goal
        - Surrounding walls (8 directions)
        - Direction to goal
        """
        x, y = pos

        # Normalized position
        norm_x = x / self.size
        norm_y = y / self.size

        # Distance to goal (normalized)
        dist_to_goal = (abs(x - self.goal_pos[0]) + abs(y - self.goal_pos[1])) / (2 * self.size)

        # Check surrounding cells (8 directions)
        surroundings = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    surroundings.append(float(self.maze[nx][ny]))
                else:
                    surroundings.append(1.0)  # Treat boundaries as walls

        # Direction to goal (normalized)
        dir_x = (self.goal_pos[0] - x) / self.size
        dir_y = (self.goal_pos[1] - y) / self.size

        features = np.array([
            norm_x, norm_y,
            dist_to_goal,
            *surroundings,
            dir_x, dir_y
        ], dtype=np.float32)

        return features
