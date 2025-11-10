"""
Database module for tracking all RL training metrics
"""
import sqlite3
import time
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class TrainingDatabase:
    def __init__(self, db_path: str = "training_data.db"):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.session_id = None
        self.initialize()

    def initialize(self):
        """Initialize database with schema"""
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()

        # Create tables
        self.cursor.executescript('''
            CREATE TABLE IF NOT EXISTS training_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                end_time TIMESTAMP,
                total_episodes INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active'
            );

            CREATE TABLE IF NOT EXISTS episodes (
                episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                episode_number INTEGER,
                total_steps INTEGER,
                total_reward REAL,
                reached_goal BOOLEAN,
                creature_level INTEGER,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                epsilon REAL,
                FOREIGN KEY (session_id) REFERENCES training_sessions(session_id)
            );

            CREATE TABLE IF NOT EXISTS steps (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_number INTEGER,
                state_x INTEGER,
                state_y INTEGER,
                action INTEGER,
                reward REAL,
                next_state_x INTEGER,
                next_state_y INTEGER,
                done BOOLEAN,
                q_values TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE TABLE IF NOT EXISTS collisions (
                collision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_number INTEGER,
                collision_type TEXT,
                position_x INTEGER,
                position_y INTEGER,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE TABLE IF NOT EXISTS rewards (
                reward_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_number INTEGER,
                reward_value REAL,
                reward_type TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE TABLE IF NOT EXISTS network_updates (
                update_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                loss_value REAL,
                learning_rate REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE TABLE IF NOT EXISTS creature_evolution (
                evolution_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                old_level INTEGER,
                new_level INTEGER,
                total_reward_at_evolution REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE TABLE IF NOT EXISTS speech_events (
                speech_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_number INTEGER,
                speech_text TEXT,
                event_type TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );
        ''')

        self.conn.commit()

        # Start a new training session
        self.cursor.execute(
            "INSERT INTO training_sessions (start_time) VALUES (?)",
            (datetime.now(),)
        )
        self.session_id = self.cursor.lastrowid
        self.conn.commit()

    def log_episode_start(self, episode_number: int, epsilon: float) -> int:
        """Log the start of a new episode"""
        self.cursor.execute('''
            INSERT INTO episodes (session_id, episode_number, start_time, epsilon, creature_level)
            VALUES (?, ?, ?, ?, 1)
        ''', (self.session_id, episode_number, datetime.now(), epsilon))
        self.conn.commit()
        return self.cursor.lastrowid

    def log_episode_end(self, episode_id: int, total_steps: int, total_reward: float,
                       reached_goal: bool, creature_level: int):
        """Log the end of an episode"""
        self.cursor.execute('''
            UPDATE episodes
            SET total_steps = ?, total_reward = ?, reached_goal = ?,
                creature_level = ?, end_time = ?
            WHERE episode_id = ?
        ''', (total_steps, total_reward, reached_goal, creature_level, datetime.now(), episode_id))
        self.conn.commit()

    def log_step(self, episode_id: int, step_number: int, state: Tuple[int, int],
                action: int, reward: float, next_state: Tuple[int, int],
                done: bool, q_values: Optional[str] = None):
        """Log a single step"""
        self.cursor.execute('''
            INSERT INTO steps (episode_id, step_number, state_x, state_y, action,
                             reward, next_state_x, next_state_y, done, q_values)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (episode_id, step_number, state[0], state[1], action, reward,
              next_state[0], next_state[1], done, q_values))
        self.conn.commit()

    def log_collision(self, episode_id: int, step_number: int,
                     collision_type: str, position: Tuple[int, int]):
        """Log a collision event"""
        self.cursor.execute('''
            INSERT INTO collisions (episode_id, step_number, collision_type, position_x, position_y)
            VALUES (?, ?, ?, ?, ?)
        ''', (episode_id, step_number, collision_type, position[0], position[1]))
        self.conn.commit()

    def log_reward(self, episode_id: int, step_number: int,
                  reward_value: float, reward_type: str):
        """Log a reward event"""
        self.cursor.execute('''
            INSERT INTO rewards (episode_id, step_number, reward_value, reward_type)
            VALUES (?, ?, ?, ?)
        ''', (episode_id, step_number, reward_value, reward_type))
        self.conn.commit()

    def log_network_update(self, episode_id: int, loss_value: float, learning_rate: float):
        """Log a neural network update"""
        self.cursor.execute('''
            INSERT INTO network_updates (episode_id, loss_value, learning_rate)
            VALUES (?, ?, ?)
        ''', (episode_id, loss_value, learning_rate))
        self.conn.commit()

    def log_evolution(self, episode_id: int, old_level: int,
                     new_level: int, total_reward: float):
        """Log creature evolution"""
        self.cursor.execute('''
            INSERT INTO creature_evolution (episode_id, old_level, new_level, total_reward_at_evolution)
            VALUES (?, ?, ?, ?)
        ''', (episode_id, old_level, new_level, total_reward))
        self.conn.commit()

    def log_speech(self, episode_id: int, step_number: int,
                  speech_text: str, event_type: str):
        """Log a speech bubble event"""
        self.cursor.execute('''
            INSERT INTO speech_events (episode_id, step_number, speech_text, event_type)
            VALUES (?, ?, ?, ?)
        ''', (episode_id, step_number, speech_text, event_type))
        self.conn.commit()

    def get_recent_episodes(self, limit: int = 100) -> List[Tuple]:
        """Get recent episode statistics"""
        self.cursor.execute('''
            SELECT episode_number, total_steps, total_reward, reached_goal, creature_level
            FROM episodes
            WHERE session_id = ?
            ORDER BY episode_number DESC
            LIMIT ?
        ''', (self.session_id, limit))
        return self.cursor.fetchall()

    def get_success_rate(self, window: int = 100) -> float:
        """Calculate success rate over recent episodes"""
        self.cursor.execute('''
            SELECT COUNT(*) as successes
            FROM (
                SELECT reached_goal
                FROM episodes
                WHERE session_id = ?
                ORDER BY episode_number DESC
                LIMIT ?
            )
            WHERE reached_goal = 1
        ''', (self.session_id, window))
        successes = self.cursor.fetchone()[0]
        return (successes / window) * 100 if window > 0 else 0

    def get_average_reward(self, window: int = 100) -> float:
        """Calculate average reward over recent episodes"""
        self.cursor.execute('''
            SELECT AVG(total_reward) as avg_reward
            FROM (
                SELECT total_reward
                FROM episodes
                WHERE session_id = ?
                ORDER BY episode_number DESC
                LIMIT ?
            )
        ''', (self.session_id, window))
        result = self.cursor.fetchone()[0]
        return result if result else 0.0

    def get_collision_stats(self) -> Dict[str, int]:
        """Get collision statistics"""
        self.cursor.execute('''
            SELECT collision_type, COUNT(*) as count
            FROM collisions
            WHERE episode_id IN (
                SELECT episode_id FROM episodes WHERE session_id = ?
            )
            GROUP BY collision_type
        ''', (self.session_id,))
        return {row[0]: row[1] for row in self.cursor.fetchall()}

    def close(self):
        """Close database connection"""
        if self.conn:
            self.cursor.execute(
                "UPDATE training_sessions SET end_time = ?, status = 'completed' WHERE session_id = ?",
                (datetime.now(), self.session_id)
            )
            self.conn.commit()
            self.conn.close()
