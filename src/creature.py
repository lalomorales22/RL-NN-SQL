"""
Creature evolution system with sprite-based graphics
"""
import pygame
import random
from typing import Tuple, List


class Creature:
    """Evolving creature that learns to navigate the maze"""

    # Evolution levels and their thresholds (based on cumulative reward)
    EVOLUTION_LEVELS = [
        {"level": 1, "name": "Blob", "threshold": 0, "color": (255, 100, 100), "size": 12},
        {"level": 2, "name": "Slime", "threshold": 500, "color": (255, 120, 120), "size": 14},
        {"level": 3, "name": "Jelly", "threshold": 1500, "color": (255, 140, 140), "size": 16},
        {"level": 4, "name": "Bouncer", "threshold": 3000, "color": (255, 160, 160), "size": 18},
        {"level": 5, "name": "Hopper", "threshold": 5000, "color": (255, 180, 100), "size": 20},
        {"level": 6, "name": "Runner", "threshold": 8000, "color": (255, 200, 80), "size": 22},
        {"level": 7, "name": "Dasher", "threshold": 12000, "color": (255, 220, 60), "size": 24},
        {"level": 8, "name": "Zoomer", "threshold": 17000, "color": (255, 255, 100), "size": 26},
        {"level": 9, "name": "Master", "threshold": 25000, "color": (100, 255, 100), "size": 28},
        {"level": 10, "name": "Legend", "threshold": 35000, "color": (100, 200, 255), "size": 30},
    ]

    # Speech bubbles for different events
    SPEECH_COLLISION = ["Ouch!", "Oof!", "Bonk!", "Oops!", "*_*", "Owie!", "Eep!"]
    SPEECH_SUCCESS = ["Yay!", "Woohoo!", "Yes!", "Got it!", "^_^", "Woo!", "Nice!"]
    SPEECH_PROGRESS = ["Hmm...", "Think...", "Maybe?", "Let's go!", "Come on!", "Almost!"]
    SPEECH_EVOLUTION = ["Level up!", "Evolved!", "Stronger!", "Amazing!", "Wow!", "YES!!!"]

    def __init__(self):
        self.level = 1
        self.total_reward = 0
        self.current_speech = None
        self.speech_timer = 0
        self.speech_duration = 60  # frames
        self.previous_level = 1

    def get_level_info(self) -> dict:
        """Get information about current evolution level"""
        for i, level_info in enumerate(self.EVOLUTION_LEVELS):
            if i == len(self.EVOLUTION_LEVELS) - 1:
                return level_info
            if self.total_reward < self.EVOLUTION_LEVELS[i + 1]["threshold"]:
                return level_info
        return self.EVOLUTION_LEVELS[-1]

    def update_reward(self, reward: float) -> bool:
        """
        Update total reward and check for evolution

        Returns:
            True if creature evolved, False otherwise
        """
        self.total_reward += reward
        level_info = self.get_level_info()
        new_level = level_info["level"]

        if new_level > self.level:
            self.level = new_level
            self.show_speech(random.choice(self.SPEECH_EVOLUTION))
            return True

        return False

    def show_speech(self, text: str):
        """Display speech bubble"""
        self.current_speech = text
        self.speech_timer = self.speech_duration

    def update(self):
        """Update speech timer"""
        if self.speech_timer > 0:
            self.speech_timer -= 1
            if self.speech_timer == 0:
                self.current_speech = None

    def on_collision(self):
        """React to collision"""
        if random.random() < 0.3:  # 30% chance to speak
            self.show_speech(random.choice(self.SPEECH_COLLISION))

    def on_success(self):
        """React to reaching goal"""
        self.show_speech(random.choice(self.SPEECH_SUCCESS))

    def on_progress(self):
        """Occasionally show thinking"""
        if random.random() < 0.01:  # 1% chance per step
            self.show_speech(random.choice(self.SPEECH_PROGRESS))

    def render(self, surface: pygame.Surface, position: Tuple[int, int], cell_size: int):
        """
        Render the creature at given position

        Args:
            surface: Pygame surface to render on
            position: (x, y) pixel position
            cell_size: Size of each cell in pixels
        """
        level_info = self.get_level_info()
        color = level_info["color"]
        size = level_info["size"]

        center_x = position[0] + cell_size // 2
        center_y = position[1] + cell_size // 2

        # Draw creature based on level
        if self.level == 1:
            # Simple blob
            pygame.draw.circle(surface, color, (center_x, center_y), size)
            # Eyes
            eye_offset = size // 3
            pygame.draw.circle(surface, (255, 255, 255), (center_x - eye_offset, center_y - 3), 3)
            pygame.draw.circle(surface, (255, 255, 255), (center_x + eye_offset, center_y - 3), 3)
            pygame.draw.circle(surface, (0, 0, 0), (center_x - eye_offset, center_y - 3), 2)
            pygame.draw.circle(surface, (0, 0, 0), (center_x + eye_offset, center_y - 3), 2)

        elif self.level <= 3:
            # Blob with glow
            # Outer glow
            glow_color = tuple(min(255, c + 50) for c in color)
            pygame.draw.circle(surface, glow_color, (center_x, center_y), size + 3)
            pygame.draw.circle(surface, color, (center_x, center_y), size)
            # Eyes
            eye_offset = size // 3
            pygame.draw.circle(surface, (255, 255, 255), (center_x - eye_offset, center_y - 4), 4)
            pygame.draw.circle(surface, (255, 255, 255), (center_x + eye_offset, center_y - 4), 4)
            pygame.draw.circle(surface, (0, 0, 0), (center_x - eye_offset, center_y - 4), 3)
            pygame.draw.circle(surface, (0, 0, 0), (center_x + eye_offset, center_y - 4), 3)

        elif self.level <= 6:
            # Creature with body
            # Body
            pygame.draw.circle(surface, color, (center_x, center_y), size)
            # Arms/legs
            pygame.draw.circle(surface, color, (center_x - size, center_y + size // 2), size // 2)
            pygame.draw.circle(surface, color, (center_x + size, center_y + size // 2), size // 2)
            # Eyes (bigger, excited)
            eye_offset = size // 3
            pygame.draw.circle(surface, (255, 255, 255), (center_x - eye_offset, center_y - 5), 5)
            pygame.draw.circle(surface, (255, 255, 255), (center_x + eye_offset, center_y - 5), 5)
            pygame.draw.circle(surface, (0, 0, 0), (center_x - eye_offset, center_y - 5), 3)
            pygame.draw.circle(surface, (0, 0, 0), (center_x + eye_offset, center_y - 5), 3)

        else:
            # Advanced creature with sparkles
            # Sparkles
            for _ in range(4):
                angle = random.random() * 6.28
                dist = size + 8
                sparkle_x = int(center_x + dist * pygame.math.Vector2(1, 0).rotate_rad(angle).x)
                sparkle_y = int(center_y + dist * pygame.math.Vector2(1, 0).rotate_rad(angle).y)
                pygame.draw.circle(surface, (255, 255, 255), (sparkle_x, sparkle_y), 2)

            # Body
            pygame.draw.circle(surface, color, (center_x, center_y), size)
            # Multiple limbs
            for i in range(4):
                angle = i * 1.57  # 90 degrees
                limb_x = int(center_x + size * pygame.math.Vector2(1, 0).rotate_rad(angle).x)
                limb_y = int(center_y + size * pygame.math.Vector2(1, 0).rotate_rad(angle).y)
                pygame.draw.circle(surface, color, (limb_x, limb_y), size // 2)

            # Eyes (star-shaped for high level)
            eye_offset = size // 3
            pygame.draw.circle(surface, (255, 255, 255), (center_x - eye_offset, center_y - 6), 6)
            pygame.draw.circle(surface, (255, 255, 255), (center_x + eye_offset, center_y - 6), 6)
            pygame.draw.circle(surface, (0, 0, 0), (center_x - eye_offset, center_y - 6), 4)
            pygame.draw.circle(surface, (0, 0, 0), (center_x + eye_offset, center_y - 6), 4)

        # Render speech bubble
        if self.current_speech:
            self.render_speech_bubble(surface, (center_x, center_y - size - 10))

    def render_speech_bubble(self, surface: pygame.Surface, position: Tuple[int, int]):
        """Render speech bubble with text"""
        if not self.current_speech:
            return

        font = pygame.font.Font(None, 20)
        text_surface = font.render(self.current_speech, True, (0, 0, 0))
        text_rect = text_surface.get_rect()

        # Bubble dimensions
        padding = 8
        bubble_width = text_rect.width + padding * 2
        bubble_height = text_rect.height + padding * 2

        bubble_x = position[0] - bubble_width // 2
        bubble_y = position[1] - bubble_height

        # Draw bubble
        bubble_rect = pygame.Rect(bubble_x, bubble_y, bubble_width, bubble_height)
        pygame.draw.rect(surface, (255, 255, 255), bubble_rect, border_radius=8)
        pygame.draw.rect(surface, (0, 0, 0), bubble_rect, 2, border_radius=8)

        # Draw tail
        tail_points = [
            (position[0], position[1]),
            (position[0] - 6, bubble_y + bubble_height),
            (position[0] + 6, bubble_y + bubble_height)
        ]
        pygame.draw.polygon(surface, (255, 255, 255), tail_points)
        pygame.draw.lines(surface, (0, 0, 0), False, [tail_points[0], tail_points[1], tail_points[2]], 2)

        # Draw text
        text_rect.center = (bubble_x + bubble_width // 2, bubble_y + bubble_height // 2)
        surface.blit(text_surface, text_rect)
