# Contributing to RL Maze Navigator

First off, thank you for considering contributing to RL Maze Navigator! It's people like you that make this project such a great learning tool. 🎉

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)

## Code of Conduct

### Our Pledge

We are committed to providing a friendly, safe, and welcoming environment for all contributors, regardless of experience level, gender identity, sexual orientation, disability, personal appearance, body size, race, ethnicity, age, religion, or nationality.

### Our Standards

**Examples of behavior that contributes to a positive environment:**
- Using welcoming and inclusive language
- Being respectful of differing viewpoints and experiences
- Gracefully accepting constructive criticism
- Focusing on what is best for the community
- Showing empathy towards other community members

**Examples of unacceptable behavior:**
- Trolling, insulting/derogatory comments, and personal or political attacks
- Public or private harassment
- Publishing others' private information without explicit permission
- Other conduct which could reasonably be considered inappropriate

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check existing issues to avoid duplicates. When creating a bug report, include:

- **Clear descriptive title**
- **Exact steps to reproduce** the problem
- **Expected behavior** vs **actual behavior**
- **Screenshots** if applicable
- **Environment details** (OS, Python version, etc.)

**Bug Report Template:**

```markdown
## Description
Brief description of the bug

## Steps to Reproduce
1. Step one
2. Step two
3. ...

## Expected Behavior
What should happen

## Actual Behavior
What actually happens

## Environment
- OS: [e.g., Arch Linux]
- Python Version: [e.g., 3.13]
- PyTorch Version: [e.g., 2.9.0]

## Additional Context
Screenshots, logs, etc.
```

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion:

- **Use a clear descriptive title**
- **Provide a detailed description** of the suggested enhancement
- **Explain why this enhancement would be useful**
- **Provide examples** of how it would work

### Your First Code Contribution

Unsure where to begin? Look for issues tagged with:
- `good first issue` - Simple issues perfect for newcomers
- `help wanted` - Issues where we need help
- `documentation` - Improvements to docs

### Priority Areas

We especially welcome contributions in:
- 🧠 **Advanced RL algorithms** (PPO, A3C, Rainbow DQN)
- 🎨 **Visualization improvements** (better graphics, animations)
- 📊 **Analytics features** (new graphs, exports)
- 🧪 **Testing** (unit tests, integration tests)
- 📚 **Documentation** (tutorials, examples, guides)
- 🐛 **Bug fixes**

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repo on GitHub, then:
git clone https://github.com/YOUR_USERNAME/RL-NN-SQL.git
cd RL-NN-SQL
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
# Install main dependencies
pip install -r requirements.txt

# Install development dependencies
pip install -r requirements-dev.txt
```

### 4. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

**Branch naming conventions:**
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation changes
- `refactor/` - Code refactoring
- `test/` - Test additions/changes

### 5. Make Your Changes

Write your code following our [coding standards](#coding-standards).

### 6. Test Your Changes

```bash
# Run tests
pytest tests/

# Check code style
flake8 src/

# Format code
black src/
isort src/

# Type checking
mypy src/
```

### 7. Commit Your Changes

```bash
git add .
git commit -m "feat: add new feature"
```

**Commit message format:**
```
<type>: <subject>

<body>

<footer>
```

**Types:**
- `feat` - New feature
- `fix` - Bug fix
- `docs` - Documentation changes
- `style` - Code style changes (formatting)
- `refactor` - Code refactoring
- `test` - Adding/updating tests
- `chore` - Maintenance tasks

**Example:**
```
feat: add prioritized experience replay

Implements PER algorithm for more efficient learning by sampling
important experiences more frequently. Includes adjustable priority
exponent and importance sampling weights.

Closes #42
```

## Pull Request Process

### Before Submitting

- [ ] Code follows the project's style guidelines
- [ ] Self-review of your own code
- [ ] Commented complex sections of code
- [ ] Updated documentation if needed
- [ ] Added tests that prove your fix/feature works
- [ ] All tests pass locally
- [ ] No new warnings introduced

### Submitting

1. **Push your branch** to your fork
   ```bash
   git push origin feature/your-feature-name
   ```

2. **Open a Pull Request** on GitHub

3. **Fill out the PR template** completely

4. **Link relevant issues** (e.g., "Closes #123")

5. **Wait for review** - be patient and responsive to feedback

### PR Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Breaking change (fix or feature causing existing functionality to change)
- [ ] Documentation update

## How Has This Been Tested?
Describe the tests you ran

## Checklist
- [ ] My code follows the style guidelines
- [ ] I have performed a self-review
- [ ] I have commented my code where needed
- [ ] I have updated the documentation
- [ ] My changes generate no new warnings
- [ ] I have added tests that prove my fix/feature works
- [ ] New and existing tests pass locally

## Screenshots (if applicable)
```

### Review Process

1. **Automated checks** must pass (if configured)
2. **At least one maintainer review** required
3. **Address feedback** by pushing new commits
4. **Squash commits** if requested
5. **Merge** once approved!

## Coding Standards

### Python Style

We follow **PEP 8** with some modifications:
- **Line length**: 100 characters (not 79)
- **Quotes**: Double quotes for strings
- **Imports**: Organized with `isort`

### Code Organization

```python
"""
Module docstring describing purpose
"""
# Standard library imports
import os
import sys

# Third-party imports
import numpy as np
import torch

# Local imports
from .utils import helper_function


class MyClass:
    """Class docstring"""

    def __init__(self):
        """Constructor docstring"""
        pass

    def public_method(self):
        """Public method docstring"""
        pass

    def _private_method(self):
        """Private method docstring"""
        pass
```

### Documentation

- **Docstrings** for all classes and functions
- **Type hints** for function parameters and returns
- **Comments** for complex logic

**Example:**
```python
def calculate_reward(
    self,
    position: Tuple[int, int],
    goal: Tuple[int, int],
    collision: bool
) -> float:
    """
    Calculate reward for current state.

    Args:
        position: Current agent position (x, y)
        goal: Goal position (x, y)
        collision: Whether agent collided with wall

    Returns:
        Float reward value

    Examples:
        >>> calc_reward((0, 0), (5, 5), False)
        -0.01
        >>> calc_reward((5, 5), (5, 5), False)
        100.0
    """
    if collision:
        return -1.0
    if position == goal:
        return 100.0
    return -0.01
```

### Naming Conventions

- **Classes**: `PascalCase`
- **Functions/Methods**: `snake_case`
- **Constants**: `UPPER_SNAKE_CASE`
- **Private**: `_leading_underscore`

## Testing Guidelines

### Writing Tests

Place tests in `tests/` directory mirroring source structure:

```
tests/
├── test_agent.py
├── test_environment.py
├── test_neural_network.py
└── ...
```

### Test Structure

```python
import pytest
from src.agent import DQNAgent


class TestDQNAgent:
    """Test suite for DQN agent"""

    @pytest.fixture
    def agent(self):
        """Create agent for testing"""
        return DQNAgent(state_size=10, action_size=4)

    def test_agent_initialization(self, agent):
        """Test agent initializes correctly"""
        assert agent.state_size == 10
        assert agent.action_size == 4

    def test_action_selection(self, agent):
        """Test action selection works"""
        state = np.random.randn(10)
        action = agent.select_action(state, explore=False)
        assert 0 <= action < 4
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_agent.py

# Run specific test
pytest tests/test_agent.py::TestDQNAgent::test_agent_initialization

# Run with verbose output
pytest -v
```

### Test Coverage

Aim for **>80% code coverage** for new features.

## Project-Specific Guidelines

### Adding New RL Algorithms

When adding new RL algorithms:

1. Create new file in `src/algorithms/`
2. Inherit from base agent class
3. Implement required methods
4. Add tests in `tests/algorithms/`
5. Update documentation
6. Add example in README

### Modifying Neural Network

- Keep networks modular and reusable
- Add docstrings explaining architecture
- Include initialization methods
- Test forward pass with sample data

### Database Changes

- Update schema in `database.py`
- Add migration script if needed
- Update documentation
- Test with real training data

### GUI Changes

- Maintain 60 FPS performance
- Test on different screen sizes
- Ensure colors are accessible
- Add keyboard shortcuts

## Getting Help

- 💬 **Discord**: [Join our server](https://discord.gg/yourserver)
- 📧 **Email**: maintainer@example.com
- 💼 **GitHub Discussions**: Ask questions
- 📖 **Documentation**: Check the wiki

## Recognition

Contributors will be:
- Listed in README.md
- Credited in release notes
- Given contributor badge
- Invited to maintainer team (active contributors)

## Questions?

Don't hesitate to ask! We're here to help you contribute successfully.

**Thank you for making RL Maze Navigator better!** 🎉🧠✨
