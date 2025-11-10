# Setup Instructions for RL Maze Navigator

## Prerequisites Installation (Arch Linux)

Since you're running on Arch Linux, you'll need to install the dependencies using `pacman` first:

```bash
# Install pip for Python 3
sudo pacman -S python-pip

# Install system dependencies for pygame
sudo pacman -S python-pygame

# Install PyTorch (CPU version for older laptops)
sudo pacman -S python-pytorch

# Or install all Python packages via pip (after installing python-pip):
pip install --user pygame torch numpy matplotlib
```

## Alternative: Using Virtual Environment (Recommended)

```bash
# Install python-virtualenv
sudo pacman -S python-virtualenv

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

Once dependencies are installed:

```bash
# Navigate to project directory
cd /home/laloadrianmorales/Desktop/RL-NN-SQL

# Run the application
python3 src/main.py
```

## Controls

- **ESC** - Quit the application
- **SPACE** - Pause/Resume training
- **+/-** - Speed up/slow down visualization

## What to Expect

1. A 20x20 maze will be generated
2. A cute red blob creature will start learning to navigate
3. The creature will evolve through 10 levels as it learns
4. Speech bubbles will appear when it hits walls or succeeds
5. Real-time analytics dashboard shows training progress
6. All data is logged to SQLite database (`training_data.db`)

## Performance Tips for Older Hardware

If the training is slow on your old Dell Inspiron:

1. Reduce FPS in `main.py` (line in MazeTrainer):
   ```python
   render_speed=30  # Instead of 60
   ```

2. Reduce maze size:
   ```python
   maze_size=15  # Instead of 20
   ```

3. Use CPU-optimized PyTorch build (installed via pacman)

## Files Structure

```
RL-NN-SQL/
├── src/
│   ├── main.py           # Main entry point
│   ├── database.py       # SQLite database handler
│   ├── environment.py    # Maze environment
│   ├── neural_network.py # DQN neural network
│   ├── agent.py          # RL agent with experience replay
│   ├── creature.py       # Creature evolution system
│   └── gui.py            # Pygame visualization
├── checkpoints/          # Saved model checkpoints
├── assets/               # Sprite assets (if any)
├── requirements.txt      # Python dependencies
└── training_data.db      # SQLite database (created on run)
```

## Troubleshooting

### "No module named pygame"
Install via: `sudo pacman -S python-pygame` or `pip install --user pygame`

### "No module named torch"
Install via: `sudo pacman -S python-pytorch` or `pip install --user torch`

### Display issues
Make sure you have a display server running (X11 or Wayland)
