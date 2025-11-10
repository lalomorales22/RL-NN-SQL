"""
Pygame GUI for visualizing the maze navigation and training progress
"""
import pygame
import numpy as np
from typing import Tuple, List, Optional
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from io import BytesIO

from creature import Creature


class GUI:
    """Main GUI class for the RL training visualization"""

    # Colors
    COLOR_BACKGROUND = (240, 240, 245)
    COLOR_WALL = (60, 60, 80)
    COLOR_EMPTY = (255, 255, 255)
    COLOR_GOAL = (100, 255, 100)
    COLOR_START = (200, 200, 255)
    COLOR_PATH = (200, 255, 200)
    COLOR_TEXT = (40, 40, 60)
    COLOR_PANEL = (250, 250, 255)

    def __init__(self, maze_size: int = 20, cell_size: int = 25, fps: int = 60):
        """
        Initialize GUI

        Args:
            maze_size: Size of the maze (maze_size x maze_size)
            cell_size: Size of each cell in pixels
            fps: Frames per second
        """
        pygame.init()
        pygame.font.init()

        self.maze_size = maze_size
        self.cell_size = cell_size
        self.fps = fps

        # Window dimensions
        self.maze_width = maze_size * cell_size
        self.maze_height = maze_size * cell_size
        self.panel_width = 400
        self.window_width = self.maze_width + self.panel_width
        self.window_height = self.maze_height

        # Create window
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        pygame.display.set_caption("RL Maze Navigator - Neural Network Training")

        # Clock for FPS
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_large = pygame.font.Font(None, 32)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)

        # Creature
        self.creature = Creature()

        # Training stats for dashboard
        self.episode_rewards = []
        self.episode_steps = []
        self.success_rate = []
        self.loss_history = []
        self.current_episode = 0
        self.current_epsilon = 1.0

        # Path trail
        self.path_trail = []
        self.max_trail_length = 50

    def handle_events(self) -> bool:
        """
        Handle pygame events

        Returns:
            False if should quit, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
        return True

    def render_maze(self, maze: np.ndarray, agent_pos: Tuple[int, int],
                    goal_pos: Tuple[int, int], start_pos: Tuple[int, int]):
        """
        Render the maze

        Args:
            maze: Maze array (0=empty, 1=wall)
            agent_pos: Current agent position
            goal_pos: Goal position
            start_pos: Start position
        """
        for i in range(self.maze_size):
            for j in range(self.maze_size):
                x = j * self.cell_size
                y = i * self.cell_size
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)

                # Determine cell color
                if (i, j) == goal_pos:
                    color = self.COLOR_GOAL
                elif (i, j) == start_pos:
                    color = self.COLOR_START
                elif maze[i][j] == 1:
                    color = self.COLOR_WALL
                else:
                    color = self.COLOR_EMPTY

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, (200, 200, 200), rect, 1)

        # Draw path trail
        if self.path_trail:
            for idx, pos in enumerate(self.path_trail):
                alpha = int(255 * (idx / len(self.path_trail)))
                x = pos[1] * self.cell_size + self.cell_size // 2
                y = pos[0] * self.cell_size + self.cell_size // 2
                color = (self.COLOR_PATH[0], self.COLOR_PATH[1], self.COLOR_PATH[2], alpha)
                pygame.draw.circle(self.screen, self.COLOR_PATH, (x, y), 3)

        # Render creature at agent position
        agent_pixel_pos = (agent_pos[1] * self.cell_size, agent_pos[0] * self.cell_size)
        self.creature.render(self.screen, agent_pixel_pos, self.cell_size)

    def add_to_path_trail(self, position: Tuple[int, int]):
        """Add position to path trail"""
        self.path_trail.append(position)
        if len(self.path_trail) > self.max_trail_length:
            self.path_trail.pop(0)

    def clear_path_trail(self):
        """Clear the path trail"""
        self.path_trail = []

    def render_dashboard(self):
        """Render the analytics dashboard on the right panel"""
        panel_x = self.maze_width
        panel_y = 0

        # Background
        panel_rect = pygame.Rect(panel_x, panel_y, self.panel_width, self.window_height)
        pygame.draw.rect(self.screen, self.COLOR_PANEL, panel_rect)
        pygame.draw.line(self.screen, (200, 200, 200), (panel_x, 0), (panel_x, self.window_height), 2)

        y_offset = 20

        # Title
        title = self.font_large.render("Training Stats", True, self.COLOR_TEXT)
        self.screen.blit(title, (panel_x + 20, y_offset))
        y_offset += 50

        # Creature level and name
        level_info = self.creature.get_level_info()
        level_text = self.font_medium.render(
            f"Creature: {level_info['name']} (Lv {level_info['level']})",
            True, self.COLOR_TEXT
        )
        self.screen.blit(level_text, (panel_x + 20, y_offset))
        y_offset += 30

        # Total reward
        reward_text = self.font_small.render(
            f"Total Reward: {self.creature.total_reward:.1f}",
            True, self.COLOR_TEXT
        )
        self.screen.blit(reward_text, (panel_x + 20, y_offset))
        y_offset += 25

        # Current episode
        episode_text = self.font_small.render(
            f"Episode: {self.current_episode}",
            True, self.COLOR_TEXT
        )
        self.screen.blit(episode_text, (panel_x + 20, y_offset))
        y_offset += 25

        # Epsilon (exploration rate)
        epsilon_text = self.font_small.render(
            f"Exploration: {self.current_epsilon:.3f}",
            True, self.COLOR_TEXT
        )
        self.screen.blit(epsilon_text, (panel_x + 20, y_offset))
        y_offset += 25

        # Recent performance
        if len(self.episode_rewards) > 0:
            recent_reward = self.episode_rewards[-1] if self.episode_rewards else 0
            recent_text = self.font_small.render(
                f"Last Reward: {recent_reward:.2f}",
                True, self.COLOR_TEXT
            )
            self.screen.blit(recent_text, (panel_x + 20, y_offset))
            y_offset += 25

        if len(self.episode_steps) > 0:
            recent_steps = self.episode_steps[-1] if self.episode_steps else 0
            steps_text = self.font_small.render(
                f"Last Steps: {recent_steps}",
                True, self.COLOR_TEXT
            )
            self.screen.blit(steps_text, (panel_x + 20, y_offset))
            y_offset += 25

        # Success rate
        if len(self.success_rate) > 0:
            success = self.success_rate[-1] if self.success_rate else 0
            success_text = self.font_small.render(
                f"Success Rate: {success:.1f}%",
                True, self.COLOR_TEXT
            )
            self.screen.blit(success_text, (panel_x + 20, y_offset))
            y_offset += 35

        # Mini graphs
        y_offset = self.render_mini_graph(
            panel_x + 20, y_offset,
            self.episode_rewards[-50:] if len(self.episode_rewards) > 0 else [],
            "Reward (Last 50 Episodes)",
            (100, 150, 255)
        )

        y_offset += 20

        y_offset = self.render_mini_graph(
            panel_x + 20, y_offset,
            self.success_rate[-50:] if len(self.success_rate) > 0 else [],
            "Success Rate",
            (100, 255, 150)
        )

    def render_mini_graph(self, x: int, y: int, data: List[float],
                         title: str, color: Tuple[int, int, int]) -> int:
        """
        Render a mini graph

        Returns:
            New y offset
        """
        if len(data) == 0:
            return y

        # Title
        title_surface = self.font_small.render(title, True, self.COLOR_TEXT)
        self.screen.blit(title_surface, (x, y))
        y += 25

        # Graph dimensions
        graph_width = 360
        graph_height = 80
        graph_rect = pygame.Rect(x, y, graph_width, graph_height)

        # Background
        pygame.draw.rect(self.screen, (255, 255, 255), graph_rect)
        pygame.draw.rect(self.screen, (200, 200, 200), graph_rect, 1)

        if len(data) > 1:
            # Normalize data
            min_val = min(data)
            max_val = max(data)
            range_val = max_val - min_val if max_val != min_val else 1

            # Draw line graph
            points = []
            for i, value in enumerate(data):
                px = x + int((i / (len(data) - 1)) * graph_width)
                normalized = (value - min_val) / range_val
                py = y + graph_height - int(normalized * graph_height)
                points.append((px, py))

            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)

            # Draw max/min labels
            max_label = self.font_small.render(f"{max_val:.1f}", True, self.COLOR_TEXT)
            min_label = self.font_small.render(f"{min_val:.1f}", True, self.COLOR_TEXT)
            self.screen.blit(max_label, (x + graph_width + 5, y))
            self.screen.blit(min_label, (x + graph_width + 5, y + graph_height - 15))

        return y + graph_height

    def update_stats(self, episode: int, epsilon: float, reward: float,
                    steps: int, success_rate: float, loss: Optional[float] = None):
        """Update training statistics"""
        self.current_episode = episode
        self.current_epsilon = epsilon
        self.episode_rewards.append(reward)
        self.episode_steps.append(steps)
        self.success_rate.append(success_rate)

        if loss is not None:
            self.loss_history.append(loss)

        # Update creature reward
        self.creature.update_reward(reward)

    def update(self):
        """Update GUI state (animations, timers, etc.)"""
        self.creature.update()

    def render(self, maze: np.ndarray, agent_pos: Tuple[int, int],
              goal_pos: Tuple[int, int], start_pos: Tuple[int, int]):
        """
        Render complete GUI

        Args:
            maze: Maze array
            agent_pos: Agent position
            goal_pos: Goal position
            start_pos: Start position
        """
        # Clear screen
        self.screen.fill(self.COLOR_BACKGROUND)

        # Render maze and creature
        self.render_maze(maze, agent_pos, goal_pos, start_pos)

        # Render dashboard
        self.render_dashboard()

        # Update display
        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        """Close the GUI"""
        pygame.quit()
