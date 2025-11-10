# RL Maze Navigator - Project Overview

## What We Built

A complete **Reinforcement Learning Neural Network application** where a cute blob creature learns to navigate through a maze using Deep Q-Learning (DQN). The creature evolves visually as it learns, displays speech bubbles, and all training data is logged to a SQLite database with real-time analytics.

## Features Implemented

### 🧠 Deep Reinforcement Learning
- **DQN (Deep Q-Network)** with PyTorch
- **Dueling DQN architecture** for better performance
- **Double DQN** to reduce overestimation
- **Experience Replay** buffer for stable learning
- **Epsilon-greedy exploration** with decay
- **Target network** with periodic updates

### 🗺️ Maze Environment
- **20x20 procedurally generated maze** with configurable wall density
- **Guaranteed solvable** paths using BFS pathfinding
- **Rich reward system**:
  - Large reward for reaching goal (+100)
  - Penalty for hitting walls (-1.0)
  - Small penalty for each step to encourage efficiency (-0.01)
  - Bonus for moving toward goal (+0.1)
- **13-dimensional state features** including position, distance, surroundings, and direction

### 🎨 Cute Evolving Creature
- **10 evolution levels** from "Blob" to "Legend"
- **Progressive visual evolution** - creature grows and gains features as it learns
- **Speech bubbles** with personality:
  - "Ouch!", "Bonk!", "Oof!" when hitting walls
  - "Yay!", "Woohoo!" when reaching goal
  - "Hmm...", "Think..." while exploring
  - "Level up!", "Evolved!" when leveling up
- **Sprite-based rendering** with eyes, limbs, sparkles at higher levels

### 📊 Integrated Analytics Dashboard
Real-time visualization showing:
- **Current creature level and name**
- **Total accumulated reward**
- **Episode number and exploration rate**
- **Success rate over last 100 episodes**
- **Reward history graph** (last 50 episodes)
- **Success rate graph** (last 50 episodes)
- **Recent performance metrics**

### 💾 Complete SQLite Database
Captures EVERYTHING:
- **Training sessions** with timestamps
- **Episodes** with rewards, steps, success status
- **Every step** with state, action, reward, Q-values
- **Collisions** with type and location
- **Reward events** categorized by type
- **Neural network updates** with loss values
- **Creature evolution** events
- **Speech bubble events**

## Technical Architecture

### Module Structure

```
src/
├── main.py           - Main training loop and coordinator
├── database.py       - SQLite database with 8 tables
├── environment.py    - Maze generation and game logic
├── neural_network.py - DQN and Dueling DQN models
├── agent.py          - RL agent with experience replay
├── creature.py       - Evolution system and rendering
└── gui.py            - Pygame visualization and dashboard
```

### Key Technologies
- **Python 3.13** - Main language
- **PyTorch** - Neural network framework
- **Pygame** - Graphics and visualization
- **NumPy** - Numerical computations
- **Matplotlib** - Graph generation
- **SQLite3** - Data persistence

## How It Works

1. **Initialization**: Creates maze, neural network, database, and GUI
2. **Episode Loop**:
   - Creature starts at top-left
   - Agent observes state (position, surroundings, etc.)
   - Neural network predicts Q-values for each action
   - Agent selects action (explore or exploit)
   - Environment executes action and returns reward
   - Experience stored in replay buffer
   - Network trains on random batch from buffer
   - GUI updates in real-time
   - Process repeats until goal reached or max steps
3. **Learning**:
   - Network learns to predict future rewards
   - Exploration rate gradually decreases
   - Target network stabilizes training
   - Creature evolves as performance improves

## Performance Optimizations

Since this runs on an old Dell Inspiron:
- **Efficient sprite rendering** using simple geometric shapes
- **Batch training** to reduce overhead
- **Configurable FPS** for speed control
- **Gradient clipping** for training stability
- **Dropout layers** to prevent overfitting
- **CPU-friendly** architecture (no GPU required)

## Running the Application

```bash
# Install dependencies (see SETUP.md)
sudo pacman -S python-pygame python-pytorch python-numpy python-matplotlib

# Run the application
./run.sh
# or
python3 src/main.py
```

## What Makes This Special

1. **Beginner-Friendly Visualization** - Watch the learning process in real-time
2. **Comprehensive Logging** - Every aspect of training is recorded
3. **Cute & Fun** - Speech bubbles and evolution make it engaging
4. **Educational** - Great for understanding RL concepts
5. **Complete System** - Database, RL, visualization all integrated
6. **Production-Ready** - Proper error handling, checkpoints, logging

## Future Enhancement Ideas

- Load and continue from saved checkpoints
- Multiple maze difficulties
- Different creature designs/themes
- Comparison mode (multiple agents)
- Export training videos
- Web-based dashboard
- More advanced RL algorithms (A3C, PPO)

## Database Schema

The SQLite database captures:
- 8 interconnected tables
- Foreign key relationships
- Timestamps for all events
- Easy to query for analysis
- Can be exported to CSV/JSON

## Credits

Built with ❤️ on an old Dell Inspiron running Arch Linux!

This project demonstrates:
- Deep Reinforcement Learning
- Neural Networks
- Game Development
- Database Design
- Real-time Visualization
- Software Architecture

---

**Have fun watching your creature learn! 🎮🧠✨**
