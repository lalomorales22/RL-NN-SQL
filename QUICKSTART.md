# Quick Start Guide

## You're all set! Everything is installed and ready to go!

### Run the Application

```bash
cd /home/laloadrianmorales/Desktop/RL-NN-SQL
./run.sh
```

That's it! The script will:
- Check for the virtual environment
- Verify all dependencies are installed
- Launch the application

### What You'll See

1. **Maze View (Left Side)**:
   - 20x20 maze with walls (dark grey)
   - Goal square (green) in bottom-right
   - Start square (light blue) in top-left
   - Your cute red blob creature learning to navigate
   - Speech bubbles: "Ouch!", "Yay!", "Hmm..."

2. **Analytics Dashboard (Right Side)**:
   - Creature level and name
   - Current episode number
   - Exploration rate (epsilon)
   - Success rate graph
   - Reward history graph
   - Real-time statistics

### Controls

- **ESC** - Exit the application
- Just watch and enjoy the learning process!

### What's Happening

The creature uses a **Deep Q-Network (DQN)** neural network to learn:
- It starts by exploring randomly (epsilon = 1.0)
- Gradually learns which actions lead to rewards
- Evolves through 10 levels as it gets better
- All data is logged to SQLite database

### Performance

On your old Dell Inspiron:
- Using **CPU-only PyTorch** (no GPU needed)
- Optimized for older hardware
- Should run smoothly at 60 FPS
- If it's slow, edit `src/main.py` line ~280 to reduce FPS

### Database

All training data is saved to `training_data.db`:
- Every step taken
- Every reward received
- Every collision
- Neural network updates
- Creature evolution events
- Speech bubble events

Query it later with:
```bash
sqlite3 training_data.db "SELECT * FROM episodes LIMIT 10;"
```

### Troubleshooting

**Black screen or pygame error?**
- Make sure you're running from a graphical session (not SSH)
- Check that X11 or Wayland is running

**Application won't start?**
- Run: `./run.sh` (it checks dependencies automatically)

**Want to reset?**
- Delete `training_data.db` to start fresh
- Delete `checkpoints/*.pt` to remove saved models

### Files Created During Training

- `training_data.db` - All training metrics
- `checkpoints/model_ep*.pt` - Model checkpoints every 100 episodes
- `model_final.pt` - Final trained model when you exit

### Have Fun!

Watch your creature learn and evolve! It's mesmerizing to see the neural network figure out the maze patterns.

The creature will:
- Hit walls a lot at first ("Ouch!", "Bonk!")
- Gradually learn better paths
- Eventually navigate efficiently
- Evolve from "Blob" → "Legend" as it learns

Enjoy your RL Neural Network adventure! 🎮🧠✨
