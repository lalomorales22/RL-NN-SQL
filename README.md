# 🎮 RL Maze Navigator

### Deep Reinforcement Learning Visualization with Evolving Creatures

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.0-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Arch Linux](https://img.shields.io/badge/Arch-Linux-1793D1?logo=arch-linux&logoColor=fff)](https://archlinux.org/)

A fun, educational, and visually engaging **Deep Q-Learning (DQN)** application where a cute blob creature learns to navigate through procedurally generated mazes. Watch in real-time as the neural network learns, the creature evolves, and comprehensive analytics are tracked in a SQLite database.

![Demo](assets/demo.gif)
*Watch the creature learn and evolve from "Blob" to "Legend"*

---

## ✨ Features

### 🧠 Deep Reinforcement Learning
- **Advanced DQN Architecture**
  - Dueling DQN for better value estimation
  - Double DQN to reduce Q-value overestimation
  - Experience Replay buffer for stable learning
  - Target network with periodic updates
  - Epsilon-greedy exploration with decay

- **Sophisticated Neural Network**
  - Multi-layer deep network (128→256→128 neurons)
  - Xavier weight initialization
  - Dropout layers for regularization
  - Smooth L1 (Huber) loss for robustness
  - Adam optimizer with gradient clipping

### 🗺️ Dynamic Maze Environment
- **Procedurally generated 20x20 mazes**
- **Guaranteed solvable** using BFS pathfinding
- **Rich reward system**:
  - +100 for reaching goal
  - -1.0 for wall collisions
  - -0.5 for boundary hits
  - +0.1 for moving toward goal
  - -0.01 per step (efficiency incentive)
- **13-dimensional state features** (position, distance, surroundings, direction)

### 🎨 Evolving Creature System
- **10 Evolution Levels**: Blob → Slime → Jelly → Bouncer → Hopper → Runner → Dasher → Zoomer → Master → Legend
- **Progressive visual changes** as creature learns
- **Dynamic speech bubbles**:
  - Collision: "Ouch!", "Bonk!", "Oof!", "Eep!"
  - Success: "Yay!", "Woohoo!", "Yes!", "^_^"
  - Thinking: "Hmm...", "Maybe?", "Let's go!"
  - Evolution: "Level up!", "Evolved!", "YES!!!"

### 📊 Real-Time Analytics Dashboard
- **Live Training Metrics**:
  - Current episode and exploration rate
  - Creature level and total reward
  - Success rate over last 100 episodes
  - Recent episode performance

- **Interactive Graphs**:
  - Reward history (last 50 episodes)
  - Success rate trends
  - Training loss visualization

### 💾 Comprehensive SQLite Database
Captures **EVERYTHING**:
- Training sessions with timestamps
- Episode metrics (steps, rewards, success)
- Every single step (state, action, reward, Q-values)
- Collision events with location and type
- Reward events categorized by source
- Neural network update logs with loss values
- Creature evolution milestones
- Speech bubble events

**8 interconnected tables** with foreign key relationships for complete traceability.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.13+ (works on 3.10+)
- Arch Linux (or any Linux/macOS/Windows with Python)
- Display server (X11/Wayland) for GUI

### Installation

```bash
# Clone the repository
git clone https://github.com/lalomorales22/RL-NN-SQL.git
cd RL-NN-SQL

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install pygame numpy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Run

```bash
# Simple - just run the script
./run.sh

# Or manually
python3 src/main.py
```

**That's it!** Watch your creature learn to navigate the maze.

---

## 🎮 Usage

### Controls

- **ESC** - Exit application
- **SPACE** - Pause/Resume training *(coming soon)*
- **+/-** - Speed up/slow down visualization *(coming soon)*

### What to Expect

1. **Initial Episodes (0-50)**: Creature explores randomly, hits walls frequently
   - Speech bubbles: "Ouch!", "Bonk!"
   - Random movement, high exploration (epsilon = 1.0)

2. **Learning Phase (50-500)**: Starts finding patterns
   - Occasional success reaching goal
   - Exploration decreases gradually
   - Creature begins evolving

3. **Mastery (500+)**: Efficient navigation
   - High success rate
   - Optimal path finding
   - Creature reaches higher evolution levels

### Output Files

- `training_data.db` - Complete training history
- `checkpoints/model_ep*.pt` - Model saves every 100 episodes
- `model_final.pt` - Final trained model on exit

---

## 🏗️ Architecture

### Project Structure

```
RL-NN-SQL/
├── src/
│   ├── main.py           # Training loop & coordinator
│   ├── agent.py          # DQN agent with experience replay
│   ├── neural_network.py # DQN & Dueling DQN models
│   ├── environment.py    # Maze generation & game logic
│   ├── creature.py       # Evolution & rendering system
│   ├── gui.py            # Pygame visualization
│   └── database.py       # SQLite logging (8 tables)
├── venv/                 # Virtual environment
├── checkpoints/          # Model checkpoints
├── assets/               # Sprites & resources
├── run.sh               # Launch script
└── requirements.txt     # Dependencies
```

### Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **ML Framework** | PyTorch 2.9.0 | Neural network training |
| **Visualization** | Pygame 2.6.1 | Real-time graphics |
| **Computation** | NumPy 2.3.4 | Numerical operations |
| **Analytics** | Matplotlib 3.10.7 | Graph generation |
| **Database** | SQLite3 | Data persistence |
| **Language** | Python 3.13 | Core implementation |

---

## 🧠 How It Works

### Reinforcement Learning Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                    Training Loop                         │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────┐
│  Environment    │───▶│  Neural Network  │───▶│ Action  │
│  (Maze State)   │    │  (DQN Q-values)  │    │ Select  │
└─────────────────┘    └──────────────────┘    └─────────┘
         │                                            │
         │                                            ▼
         │                                     ┌─────────────┐
         │                                     │   Execute   │
         │                                     │   Action    │
         │                                     └─────────────┘
         │                                            │
         ▼                                            ▼
┌─────────────────────────────────────────────────────────┐
│              Experience Replay Buffer                    │
│  Store: (state, action, reward, next_state, done)       │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│              Train Neural Network                        │
│  Sample random batch → Compute loss → Update weights    │
└─────────────────────────────────────────────────────────┘
```

### Key Algorithms

1. **Q-Learning**: Learn optimal action-value function Q(s,a)
2. **Experience Replay**: Break correlation between consecutive samples
3. **Target Network**: Stabilize learning with frozen Q-targets
4. **Epsilon-Greedy**: Balance exploration vs exploitation

### Reward Shaping

```python
Reward = {
    +100.0  : Reached goal
    -1.0    : Hit wall
    -0.5    : Hit boundary
    +0.1    : Moved closer to goal
    -0.01   : Each step (encourages efficiency)
}
```

---

## 🗃️ Database Schema

### Core Tables

**training_sessions** - Training runs
**episodes** - Individual episode metrics
**steps** - Every action taken
**collisions** - Wall/boundary hits
**rewards** - Reward events
**network_updates** - Training iterations
**creature_evolution** - Level-up events
**speech_events** - Speech bubble logs

### Example Queries

```sql
-- Average reward by episode
SELECT episode_number, AVG(total_reward)
FROM episodes
GROUP BY episode_number;

-- Collision frequency
SELECT collision_type, COUNT(*)
FROM collisions
GROUP BY collision_type;

-- Success rate over time
SELECT
  episode_number / 10 * 10 as episode_range,
  AVG(CASE WHEN reached_goal THEN 1 ELSE 0 END) * 100 as success_rate
FROM episodes
GROUP BY episode_range;
```

---

## 🚧 Roadmap & Future Plans

### 🎯 Short-Term Enhancements

#### Training Improvements
- [ ] **Prioritized Experience Replay (PER)** - Sample important experiences more frequently
- [ ] **N-Step Returns** - Use multi-step TD targets for faster learning
- [ ] **Noisy Networks** - Replace epsilon-greedy with learned exploration
- [ ] **Reward Normalization** - Standardize rewards for stable training
- [ ] **Gradient-based Exploration** - Add parameter noise for better exploration

#### Neural Network Architecture
- [ ] **Rainbow DQN** - Combine multiple DQN improvements
- [ ] **Distributional RL (C51)** - Learn reward distributions instead of expectations
- [ ] **Attention Mechanisms** - Let network focus on relevant maze regions
- [ ] **Residual Connections** - Enable deeper networks
- [ ] **Recurrent Networks (LSTM/GRU)** - Add memory for partial observability

### 🎨 Visualization & UX
- [ ] **Heatmap Overlay** - Show learned value function on maze
- [ ] **Attention Visualization** - Display what network "sees"
- [ ] **3D Creature Models** - Upgrade from 2D sprites to 3D
- [ ] **Particle Effects** - Add visual flair for collisions/success
- [ ] **Sound Effects** - Audio feedback for events
- [ ] **Replay System** - Scrub through training history
- [ ] **Multiple Camera Views** - First-person, top-down, follow modes

### 🧪 Advanced RL Features

#### Multi-Agent Systems
- [ ] **Competitive Learning** - Multiple creatures racing
- [ ] **Cooperative Learning** - Creatures help each other
- [ ] **Evolutionary Strategies** - Population-based training
- [ ] **Self-Play** - Learn by competing against past versions

#### Curriculum Learning
- [ ] **Difficulty Progression** - Start with easy mazes, increase complexity
- [ ] **Adaptive Maze Generation** - Generate mazes at learner's skill level
- [ ] **Task Decomposition** - Break complex navigation into subtasks
- [ ] **Transfer Learning** - Apply knowledge to different maze layouts

#### Advanced Algorithms
- [ ] **Actor-Critic Methods (A3C, SAC)** - Policy gradient approaches
- [ ] **Proximal Policy Optimization (PPO)** - More stable policy learning
- [ ] **Model-Based RL** - Learn environment model for planning
- [ ] **Hierarchical RL** - Learn high-level strategies and low-level controls
- [ ] **Inverse RL** - Learn from expert demonstrations
- [ ] **Meta-Learning** - Learn to learn new mazes quickly

### 🌐 Platform & Integration

#### Web Interface
- [ ] **Web-based Dashboard** - Browser visualization with Three.js
- [ ] **REST API** - Control training remotely
- [ ] **WebSocket Streaming** - Real-time data to web clients
- [ ] **Cloud Training** - Distributed training across machines

#### Data & Analytics
- [ ] **TensorBoard Integration** - Professional ML logging
- [ ] **Plotly Interactive Graphs** - Better visualization tools
- [ ] **Export to Video** - Record training runs as MP4
- [ ] **CSV/JSON Export** - Extract data for external analysis
- [ ] **Jupyter Notebook Examples** - Analysis tutorials

#### Mobile & VR
- [ ] **Mobile App** - iOS/Android version
- [ ] **VR Maze Navigation** - Immersive first-person view
- [ ] **AR Overlay** - Project maze on real surfaces

### 🎓 Educational Features
- [ ] **Tutorial Mode** - Step-by-step RL concepts
- [ ] **Interactive Hyperparameters** - Adjust learning rate, epsilon live
- [ ] **Comparison Mode** - Run different algorithms side-by-side
- [ ] **Explainability Tools** - Understand why actions were chosen
- [ ] **Certification Course** - Learn RL by building on this project

### 🔬 Research Extensions
- [ ] **Dynamic Obstacles** - Moving walls, enemies
- [ ] **Partial Observability** - Limited vision range
- [ ] **Continuous Action Space** - Analog movement
- [ ] **Multi-Objective Learning** - Optimize speed AND safety
- [ ] **Safe RL** - Constraints to prevent dangerous actions
- [ ] **Offline RL** - Learn from pre-collected data
- [ ] **Fairness in RL** - Ensure equitable learning across scenarios

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

### Areas We Need Help
- 🐛 Bug fixes and stability improvements
- 📚 Documentation and tutorials
- 🎨 Better graphics and animations
- 🧠 Advanced RL algorithms implementation
- 🧪 Unit tests and integration tests
- 🌍 Internationalization (i18n)

### How to Contribute

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **Push to branch** (`git push origin feature/amazing-feature`)
5. **Open a Pull Request**

### Development Setup

```bash
# Clone your fork
git clone https://github.com/lalomorales22/RL-NN-SQL.git

# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Run linter
flake8 src/
```

---

## 📊 Performance

### Benchmarks (Dell Inspiron, CPU-only)

| Metric | Value |
|--------|-------|
| **FPS** | 60 |
| **Training Speed** | ~1000 steps/sec |
| **Memory Usage** | ~500 MB |
| **Startup Time** | <5 seconds |
| **Episodes to Learn** | ~500-1000 |

Optimized for old hardware - no GPU required!

---

## 🐛 Troubleshooting

### Common Issues

**Black screen / No display**
- Ensure X11/Wayland is running
- Check `$DISPLAY` environment variable
- Try: `export DISPLAY=:0`

**Slow performance**
- Reduce FPS in `src/main.py` (line ~280)
- Reduce maze size to 15x15
- Close other applications

**Import errors**
- Activate virtual environment: `source venv/bin/activate`
- Reinstall dependencies: `pip install -r requirements.txt`

**Database locked error**
- Close other instances of the app
- Delete `training_data.db` to start fresh

---

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

You are free to:
- ✅ Use commercially
- ✅ Modify
- ✅ Distribute
- ✅ Sublicense

---

## 🙏 Acknowledgments

### Inspiration
- **OpenAI Gym** - RL environment design patterns
- **DeepMind DQN** - Original Deep Q-Learning paper
- **Stable Baselines3** - RL algorithm implementations

### Built With
- ❤️ on an old Dell Inspiron running Arch Linux
- 🧠 Powered by PyTorch and Python
- 🎨 Visualized with Pygame
- 💾 Data tracked in SQLite

### Special Thanks
- **Sutton & Barto** - "Reinforcement Learning: An Introduction"
- **Spinning Up in Deep RL** - Excellent RL resource by OpenAI
- **The Pygame Community** - Great documentation and examples

---

## 📚 Learn More

### Resources
- [Reinforcement Learning Book (Sutton & Barto)](http://incompleteideas.net/book/the-book.html)
- [OpenAI Spinning Up](https://spinningup.openai.com/)
- [PyTorch RL Tutorials](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
- [Deep RL Course](https://huggingface.co/learn/deep-rl-course)

### Related Projects
- [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)
- [RLlib](https://github.com/ray-project/ray)

---

## 📧 Contact

**Project Maintainer**: [@lalomorales22](https://github.com/lalomorales22)

**Issues**: [GitHub Issues](https://github.com/lalomorales22/RL-NN-SQL/issues)

**Discussions**: [GitHub Discussions](https://github.com/lalomorales22/RL-NN-SQL/discussions)

---

## ⭐ Star History

If you find this project helpful, please consider giving it a star! ⭐

---

<div align="center">

**Made with 🧠 and ❤️**

*Watch. Learn. Evolve.* 🎮✨

[Report Bug](https://github.com/lalomorales22/RL-NN-SQL/issues) ·
[Request Feature](https://github.com/lalomorales22/RL-NN-SQL/issues) ·
[Documentation](https://github.com/lalomorales22/RL-NN-SQL/wiki)

</div>
