"""
Deep Q-Network (DQN) for maze navigation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, input_size: int = 13, hidden_sizes: list = [128, 256, 128], output_size: int = 4):
        """
        Deep Q-Network

        Args:
            input_size: Size of state feature vector (default 13 from environment)
            hidden_sizes: List of hidden layer sizes for deep network
            output_size: Number of actions (4: up, right, down, left)
        """
        super(DQN, self).__init__()

        # Build layers dynamically
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))  # Prevent overfitting
            prev_size = hidden_size

        # Output layer
        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize network weights"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """Forward pass through network"""
        return self.network(x)


class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture - separates state value and action advantages
    Generally performs better than standard DQN
    """
    def __init__(self, input_size: int = 13, hidden_size: int = 256, output_size: int = 4):
        super(DuelingDQN, self).__init__()

        # Shared feature layers
        self.feature_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size)
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize network weights"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """
        Forward pass through dueling architecture
        Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        """
        features = self.feature_layer(x)

        value = self.value_stream(features)
        advantages = self.advantage_stream(features)

        # Combine value and advantages
        # Subtract mean advantage for stability
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))

        return q_values


def create_network(network_type: str = "dueling", **kwargs):
    """
    Factory function to create a network

    Args:
        network_type: "standard" or "dueling"
        **kwargs: Additional arguments for network initialization

    Returns:
        Neural network model
    """
    if network_type == "dueling":
        return DuelingDQN(**kwargs)
    else:
        return DQN(**kwargs)
