import numpy as np #type: ignore
import gymnasium as gym #type: ignore
import random
import matplotlib.pyplot as plt #type: ignore


def discretize(bins, state):
    state_variable = [np.linspace(-1, 1, bins + 1), np.linspace(-1, 1, bins + 1),
                      np.linspace(-1, 1, bins + 1), np.linspace(-1, 1, bins + 1),
                      np.linspace(-12.566371, 12.566371, bins + 1), np.linspace(-28.274334, 28.274334, bins + 1)]
    discretized_state = []
    for i in range(len(state)):
        index_bin = np.digitize(state[i], state_variable[i])
        index_bin = index_bin - 1
        index_bin = np.clip(index_bin, 0, bins-1)
        discretized_state.append(index_bin)

    return(tuple(discretized_state))
    

def Q_Agent(env, alpha, gamma, epsilon, epsilon_decay, epsilon_min, n_episodes, bins):
    Q_table = np.zeros((bins, bins, bins, bins, bins, bins, env.action_space.n))
    epsilon_liste = []

    for i in range(n_episodes):
        state, _ = env.reset()
        discretize_state = discretize(bins, state)

        episode_over = False
    
        while not episode_over:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q_table[discretize_state, :])
            
            new_state, reward, terminated, truncated, info = env.step(action)
            new_discretize_state = discretize(bins, new_state)

            best_next_action = np.max(Q_table[new_discretize_state])
            target = reward + gamma*best_next_action

            Q_table[discretize_state + (action,)] = Q_table[discretize_state + (action,)] + alpha*(target - Q_table[discretize_state + (action,)])

            discretize_state = new_discretize_state

            episode_over = terminated or truncated

    
        epsilon = max(epsilon_min, epsilon*epsilon_decay)

        epsilon_liste.append(epsilon)

    return Q_table, epsilon_liste


