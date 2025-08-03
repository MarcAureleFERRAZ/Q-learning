from Q_learning import *

env = gym.make('Acrobot-v1')

alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.9
epsilon_min = 0.01
n_episodes = 100
bins = 6

Q_table, epsilon_liste = Q_Agent(env, alpha, gamma, epsilon, epsilon_decay, epsilon_min, n_episodes, bins)


step_ep = []
epsilons = []

for episode in range(n_episodes):
    steps = 0
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        discretized_state = discretize(bins, state)
        action = np.argmax(Q_table[discretized_state])
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
    step_ep.append(steps)

env.close()
    


plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(step_ep)
plt.title("Steps par épisode")
plt.xlabel("Épisode")
plt.ylabel("Récompense totale")

plt.subplot(1,2,2)
plt.plot(epsilon_liste)
plt.title("Évolution de l'exploration (epsilon)")
plt.xlabel("Épisode")
plt.ylabel("Epsilon")

plt.show()