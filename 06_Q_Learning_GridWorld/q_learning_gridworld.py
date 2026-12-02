"""
Aim: Applying reinforcement learning algorithms to solve complex decision-making problems.
"""

import random
import numpy as np


def get_reward(state: tuple[int, int], goal_state: tuple[int, int], obstacle_state: tuple[int, int]) -> int:
    if state == goal_state:
        return 10
    if state == obstacle_state:
        return -10
    return -1


def is_valid_state(state: tuple[int, int], grid_size: int, obstacle_state: tuple[int, int]) -> bool:
    return 0 <= state[0] < grid_size and 0 <= state[1] < grid_size and state != obstacle_state


def main() -> None:
    random.seed(42)
    np.random.seed(42)

    grid_size = 3
    goal_state = (2, 2)
    obstacle_state = (1, 1)
    actions = ["up", "down", "left", "right"]
    action_to_delta = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }

    q_table = np.zeros((grid_size, grid_size, len(actions)))

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    epsilon_decay = 0.99
    min_epsilon = 0.1
    episodes = 200

    for episode in range(episodes):
        state = (0, 0)
        total_reward = 0

        while state != goal_state:
            if random.uniform(0, 1) < epsilon:
                action = random.choice(actions)
            else:
                action = actions[int(np.argmax(q_table[state[0], state[1]]))]

            delta = action_to_delta[action]
            next_state = (state[0] + delta[0], state[1] + delta[1])

            if not is_valid_state(next_state, grid_size, obstacle_state):
                next_state = state

            reward = get_reward(next_state, goal_state, obstacle_state)
            total_reward += reward

            best_next_action = np.max(q_table[next_state[0], next_state[1]])
            action_idx = actions.index(action)
            q_table[state[0], state[1], action_idx] += alpha * (
                reward + gamma * best_next_action - q_table[state[0], state[1], action_idx]
            )

            state = next_state

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        print(f"Episode {episode + 1}: Total Reward = {total_reward}")

    policy = np.full((grid_size, grid_size), " ")
    for i in range(grid_size):
        for j in range(grid_size):
            if (i, j) == goal_state:
                policy[i, j] = "G"
            elif (i, j) == obstacle_state:
                policy[i, j] = "X"
            else:
                best_action = int(np.argmax(q_table[i, j]))
                policy[i, j] = actions[best_action][0].upper()

    print("\nLearned Policy:")
    print(policy)


if __name__ == "__main__":
    main()
