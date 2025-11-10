"""
DQN Agent with experience replay and epsilon-greedy exploration
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
from typing import Tuple

from neural_network import create_network


# Experience tuple
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayMemory:
    """Experience replay buffer"""
    def __init__(self, capacity: int = 10000):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        """Add experience to memory"""
        self.memory.append(Experience(*args))

    def sample(self, batch_size: int):
        """Sample random batch of experiences"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    """DQN Agent with Double DQN and target network"""
    def __init__(
        self,
        state_size: int = 13,
        action_size: int = 4,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        memory_capacity: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        network_type: str = "dueling"
    ):
        """
        Initialize DQN Agent

        Args:
            state_size: Size of state feature vector
            action_size: Number of possible actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Decay rate for epsilon
            memory_capacity: Size of replay memory
            batch_size: Size of training batches
            target_update_freq: How often to update target network (in episodes)
            network_type: "standard" or "dueling"
        """
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learning_rate = learning_rate

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Policy network (online network)
        self.policy_net = create_network(
            network_type=network_type,
            input_size=state_size,
            output_size=action_size
        ).to(self.device)

        # Target network
        self.target_net = create_network(
            network_type=network_type,
            input_size=state_size,
            output_size=action_size
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network is always in eval mode

        # Optimizer and loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.SmoothL1Loss()  # Huber loss - more robust than MSE

        # Replay memory
        self.memory = ReplayMemory(memory_capacity)

        # Training stats
        self.episodes_trained = 0
        self.steps_trained = 0

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """
        Select action using epsilon-greedy policy

        Args:
            state: Current state features
            explore: Whether to use epsilon-greedy (False for evaluation)

        Returns:
            Selected action (0-3)
        """
        # Epsilon-greedy exploration
        if explore and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        # Exploitation: choose best action according to policy network
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(1).item()

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions in given state"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.cpu().numpy()[0]

    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self) -> float:
        """
        Perform one training step

        Returns:
            Loss value
        """
        if len(self.memory) < self.batch_size:
            return 0.0

        # Sample batch from memory
        batch = self.memory.sample(self.batch_size)

        # Unpack batch
        states = torch.FloatTensor([e.state for e in batch]).to(self.device)
        actions = torch.LongTensor([e.action for e in batch]).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in batch]).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in batch]).to(self.device)
        dones = torch.FloatTensor([e.done for e in batch]).unsqueeze(1).to(self.device)

        # Current Q values
        current_q_values = self.policy_net(states).gather(1, actions)

        # Double DQN: use policy network to select action, target network to evaluate
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.steps_trained += 1

        return loss.item()

    def update_target_network(self):
        """Copy weights from policy network to target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def episode_end(self):
        """Call at end of each episode"""
        self.episodes_trained += 1
        self.decay_epsilon()

        # Update target network periodically
        if self.episodes_trained % self.target_update_freq == 0:
            self.update_target_network()

    def save(self, filepath: str):
        """Save model checkpoint"""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episodes_trained': self.episodes_trained,
            'steps_trained': self.steps_trained,
        }, filepath)

    def load(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episodes_trained = checkpoint['episodes_trained']
        self.steps_trained = checkpoint['steps_trained']
