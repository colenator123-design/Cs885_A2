import numpy as np
import MDP
import RL2
import matplotlib.pyplot as plt


def sampleBernoulli(mean):
    ''' function to obtain a sample from a Bernoulli distribution

    Input:
    mean -- mean of the Bernoulli
    
    Output:
    sample -- sample (0 or 1)
    '''

    if np.random.rand(1) < mean: return 1
    else: return 0


# Multi-arm bandit problems (3 arms with probabilities 0.3, 0.5 and 0.7)
T = np.array([[[1]],[[1]],[[1]]])
R = np.array([[0.3],[0.5],[0.7]])
discount = 0.999
mdp = MDP.MDP(T,R,discount)
banditProblem = RL2.RL2(mdp,sampleBernoulli)

# Simulation parameters
nIterations = 200
nTrials = 1000

# Store rewards for each iteration and trial
eg_all_trials_rewards = np.zeros((nTrials, nIterations))
ts_all_trials_rewards = np.zeros((nTrials, nIterations))
ucb_all_trials_rewards = np.zeros((nTrials, nIterations))

print("Running Epsilon-greedy Bandit simulations...")
for trial in range(nTrials):
    # Re-initialize bandit problem for each trial
    temp_bandit_problem = RL2.RL2(mdp, sampleBernoulli)
    _, eg_rewards_history = temp_bandit_problem.epsilonGreedyBandit(nIterations=nIterations)
    eg_all_trials_rewards[trial, :] = eg_rewards_history

print("Running Thompson Sampling Bandit simulations...")
for trial in range(nTrials):
    # Re-initialize bandit problem for each trial
    temp_bandit_problem = RL2.RL2(mdp, sampleBernoulli)
    _, ts_rewards_history = temp_bandit_problem.thompsonSamplingBandit(prior=np.ones([mdp.nActions,2]), nIterations=nIterations)
    ts_all_trials_rewards[trial, :] = ts_rewards_history

print("Running UCB Bandit simulations...")
for trial in range(nTrials):
    # Re-initialize bandit problem for each trial
    temp_bandit_problem = RL2.RL2(mdp, sampleBernoulli)
    _, ucb_rewards_history = temp_bandit_problem.UCBbandit(nIterations=nIterations)
    ucb_all_trials_rewards[trial, :] = ucb_rewards_history

# Calculate average rewards over trials
eg_avg_rewards = np.mean(eg_all_trials_rewards, axis=0)
ts_avg_rewards = np.mean(ts_all_trials_rewards, axis=0)
ucb_avg_rewards = np.mean(ucb_all_trials_rewards, axis=0)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(range(nIterations), eg_avg_rewards, label='Epsilon-greedy (epsilon = 1 / # iterations)')
plt.plot(range(nIterations), ts_avg_rewards, label='Thompson Sampling')
plt.plot(range(nIterations), ucb_avg_rewards, label='UCB')
plt.xlabel('Iteration #')
plt.ylabel(f'Average Reward Earned (over {nTrials} trials)')
plt.title('Multi-armed Bandit Problem Comparison')
plt.legend()
plt.grid(True)
plt.savefig('bandit_comparison.png')
plt.show()

print("\nGraph saved as bandit_comparison.png")