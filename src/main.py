"""
Main training loop for the RL Maze Navigator
"""
import sys
import pygame
import numpy as np
import json
from typing import Optional

from database import TrainingDatabase
from environment import MazeEnvironment
from agent import DQNAgent
from gui import GUI


class MazeTrainer:
    """Main training coordinator"""

    def __init__(
        self,
        maze_size: int = 20,
        wall_density: float = 0.2,
        max_episodes: int = 10000,
        render_speed: int = 60,
        train_every: int = 1
    ):
        """
        Initialize the training system

        Args:
            maze_size: Size of maze (maze_size x maze_size)
            wall_density: Density of walls in maze
            max_episodes: Maximum episodes to train
            render_speed: Rendering FPS (higher = faster)
            train_every: Train the network every N steps
        """
        print("🎮 Initializing RL Maze Navigator...")

        # Initialize components
        print("📊 Setting up database...")
        self.db = TrainingDatabase("training_data.db")

        print("🗺️  Generating maze...")
        self.env = MazeEnvironment(size=maze_size, wall_density=wall_density)

        print("🧠 Creating neural network...")
        self.agent = DQNAgent(
            state_size=13,  # Features from environment
            action_size=4,  # up, right, down, left
            learning_rate=0.001,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=0.995,
            memory_capacity=10000,
            batch_size=64,
            target_update_freq=10,
            network_type="dueling"
        )

        print("🎨 Setting up GUI...")
        self.gui = GUI(maze_size=maze_size, cell_size=25, fps=render_speed)

        self.max_episodes = max_episodes
        self.train_every = train_every
        self.running = True
        self.episode = 0

        # Training state
        self.paused = False
        self.speed_multiplier = 1

        print("✅ Initialization complete!\n")
        print("🎯 Training Goal: Navigate a red blob through a maze using deep reinforcement learning")
        print("📈 The creature will evolve as it learns!")
        print("\n⌨️  Controls:")
        print("   ESC - Quit")
        print("   SPACE - Pause/Resume")
        print("   + / - - Speed up / Slow down\n")

    def train_episode(self) -> dict:
        """
        Train for one episode

        Returns:
            Episode statistics dict
        """
        # Reset environment
        state = self.env.reset()
        self.gui.clear_path_trail()

        # Log episode start
        episode_id = self.db.log_episode_start(self.episode, self.agent.epsilon)

        total_reward = 0
        steps = 0
        done = False
        losses = []

        while not done and self.running:
            # Handle events
            self.running = self.gui.handle_events()

            # Get state features
            state_features = self.env.get_state_features(state)

            # Select action
            action = self.agent.select_action(state_features)

            # Take step in environment
            next_state, reward, done, info = self.env.step(action)
            next_state_features = self.env.get_state_features(next_state)

            # Store experience
            self.agent.store_experience(
                state_features,
                action,
                reward,
                next_state_features,
                done
            )

            # Train agent
            if steps % self.train_every == 0:
                loss = self.agent.train_step()
                if loss > 0:
                    losses.append(loss)
                    self.db.log_network_update(episode_id, loss, self.agent.learning_rate)

            # Log step
            q_values = self.agent.get_q_values(state_features)
            self.db.log_step(
                episode_id, steps, state, action, reward,
                next_state, done, json.dumps(q_values.tolist())
            )

            # Log events
            if info['collision']:
                self.db.log_collision(
                    episode_id, steps,
                    info['collision_type'], state
                )
                self.gui.creature.on_collision()
            elif info['reached_goal']:
                self.gui.creature.on_success()
            else:
                self.gui.creature.on_progress()

            # Log reward
            self.db.log_reward(
                episode_id, steps, reward,
                "goal" if info['reached_goal'] else "step"
            )

            # Update visualization
            self.gui.add_to_path_trail(state)
            self.gui.update()
            self.gui.render(
                self.env.render(),
                self.env.agent_pos,
                self.env.goal_pos,
                self.env.start_pos
            )

            # Update state
            state = next_state
            total_reward += reward
            steps += 1

        # Episode end
        self.agent.episode_end()

        # Check for evolution
        old_level = self.gui.creature.level
        evolved = self.gui.creature.update_reward(0)  # Check without adding reward
        if evolved:
            self.db.log_evolution(
                episode_id,
                old_level,
                self.gui.creature.level,
                self.gui.creature.total_reward
            )

        # Log episode end
        reached_goal = state == self.env.goal_pos
        self.db.log_episode_end(
            episode_id, steps, total_reward,
            reached_goal, self.gui.creature.level
        )

        # Update GUI stats
        success_rate = self.db.get_success_rate(window=100)
        avg_loss = sum(losses) / len(losses) if losses else 0
        self.gui.update_stats(
            self.episode,
            self.agent.epsilon,
            total_reward,
            steps,
            success_rate,
            avg_loss
        )

        return {
            'episode': self.episode,
            'steps': steps,
            'reward': total_reward,
            'reached_goal': reached_goal,
            'epsilon': self.agent.epsilon,
            'success_rate': success_rate
        }

    def train(self):
        """Main training loop"""
        print("🚀 Starting training...\n")

        try:
            while self.episode < self.max_episodes and self.running:
                # Train one episode
                stats = self.train_episode()

                # Print progress
                if self.episode % 10 == 0:
                    print(
                        f"Episode {stats['episode']:4d} | "
                        f"Steps: {stats['steps']:4d} | "
                        f"Reward: {stats['reward']:7.2f} | "
                        f"Success: {'✓' if stats['reached_goal'] else '✗'} | "
                        f"ε: {stats['epsilon']:.3f} | "
                        f"Success Rate: {stats['success_rate']:5.1f}% | "
                        f"Level: {self.gui.creature.level}"
                    )

                # Save checkpoint every 100 episodes
                if self.episode % 100 == 0 and self.episode > 0:
                    self.agent.save(f"checkpoints/model_ep{self.episode}.pt")
                    print(f"💾 Saved checkpoint at episode {self.episode}")

                self.episode += 1

        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user")

        finally:
            self.cleanup()

    def cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up...")

        # Save final model
        print("💾 Saving final model...")
        self.agent.save("model_final.pt")

        # Close database
        print("📊 Closing database...")
        self.db.close()

        # Close GUI
        print("🎨 Closing GUI...")
        self.gui.close()

        print("✅ Training session complete!")
        print(f"📈 Trained for {self.episode} episodes")
        print(f"🏆 Final creature level: {self.gui.creature.level}")
        print(f"💰 Total reward accumulated: {self.gui.creature.total_reward:.2f}")
        print(f"📁 Data saved to: training_data.db")


def main():
    """Main entry point"""
    print("=" * 60)
    print("🎮 RL MAZE NAVIGATOR - Neural Network Training")
    print("=" * 60)
    print()

    # Create trainer
    trainer = MazeTrainer(
        maze_size=20,
        wall_density=0.2,
        max_episodes=10000,
        render_speed=60,
        train_every=1
    )

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
