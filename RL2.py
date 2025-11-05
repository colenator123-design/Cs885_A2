import numpy as np
import MDP

class RL2:
    def __init__(self,mdp,sampleReward):
        '''Constructor for the RL class

        Inputs:
        mdp -- Markov decision process (T, R, discount)
        sampleReward -- Function to sample rewards (e.g., bernoulli, Gaussian).
        This function takes one argument: the mean of the distributon and 
        returns a sample from the distribution.
        '''

        self.mdp = mdp
        self.sampleReward = sampleReward

    def sampleRewardAndNextState(self,state,action):
        '''Procedure to sample a reward and the next state
        reward ~ Pr(r)
        nextState ~ Pr(s'|s,a)

        Inputs:
        state -- current state
        action -- action to be executed

        Outputs: 
        reward -- sampled reward
        nextState -- sampled next state
        '''

        reward = self.sampleReward(self.mdp.R[action,state])
        cumProb = np.cumsum(self.mdp.T[action,state,:])
        nextState = np.where(cumProb >= np.random.rand(1))[0][0]
        return [reward,nextState]

    def modelBasedRL(self,s0,defaultT,initialR,nEpisodes,nSteps,epsilon=0):
        '''Model-based Reinforcement Learning with epsilon greedy 
        exploration.  This function should use value iteration,
        policy iteration or modified policy iteration to update the policy at each step

        Inputs:
        s0 -- initial state
        defaultT -- default transition function when a state-action pair has not been vsited
        initialR -- initial estimate of the reward function
        nEpisodes -- # of episodes (one episode consists of a trajectory of nSteps that starts in s0
        nSteps -- # of steps per episode
        epsilon -- probability with which an action is chosen at random

        Outputs: 
        V -- final value function
        policy -- final policy
        cumulative_rewards_history -- list of cumulative discounted rewards per episode
        '''

        nStates = self.mdp.nStates
        nActions = self.mdp.nActions
        discount = self.mdp.discount

        # Initialize model parameters
        T_hat = defaultT.copy()
        R_hat = initialR.copy()

        # Counters for model learning
        N_sa = np.zeros((nActions, nStates)) # N(s,a)
        N_sas = np.zeros((nActions, nStates, nStates)) # N(s,a,s')
        Sum_r = np.zeros((nActions, nStates)) # Sum of rewards for (s,a)

        V = np.zeros(nStates)
        policy = np.zeros(nStates, dtype=int)
        
        cumulative_rewards_history = [] # New list to store rewards per episode

        for episode in range(nEpisodes):
            s = s0
            episode_cumulative_reward = 0
            current_discount_factor = 1.0 # For discounted reward calculation within episode

            for step in range(nSteps):
                # Epsilon-greedy action selection
                if np.random.rand() < epsilon:
                    action = np.random.randint(nActions)
                else:
                    # If policy is not yet meaningful (e.g., all zeros), explore randomly
                    # This condition ensures initial exploration before a policy is learned
                    if np.all(policy == 0) and episode == 0 and step == 0:
                        action = np.random.randint(nActions)
                    else:
                        action = policy[s]
                
                # Execute action and observe
                reward, nextState = self.sampleRewardAndNextState(s, action)
                
                # Update model counts
                N_sa[action, s] += 1
                N_sas[action, s, nextState] += 1
                Sum_r[action, s] += reward
                
                # Update estimated R_hat and T_hat
                # Only update if N_sa[action, s] > 0 to avoid division by zero
                if N_sa[action, s] > 0:
                    R_hat[action, s] = Sum_r[action, s] / N_sa[action, s]

                    for s_prime in range(nStates):
                        T_hat[action, s, s_prime] = N_sas[action, s, s_prime] / N_sa[action, s]
                
                # Planning: Use Value Iteration to update V and policy
                # Create a temporary MDP with the learned model
                learned_mdp = MDP.MDP(T_hat, R_hat, discount)
                
                # Use current V as initial V for value iteration
                V, _, _ = learned_mdp.valueIteration(V)
                policy = learned_mdp.extractPolicy(V)
                
                episode_cumulative_reward += current_discount_factor * reward
                current_discount_factor *= discount # Use MDP's discount for episode reward calculation
                
                s = nextState
                if s == self.mdp.nStates - 1: # If reached absorbing state (end state)
                    break
            cumulative_rewards_history.append(episode_cumulative_reward)
        
        return [V, policy, cumulative_rewards_history]

    def qLearning(self,s0,initialQ,nEpisodes,nSteps,epsilon=0):
        '''Q-learning algorithm with epsilon greedy exploration.

        Inputs:
        s0 -- initial state
        initialQ -- initial Q-function
        nEpisodes -- # of episodes (one episode consists of a trajectory of nSteps that starts in s0
        nSteps -- # of steps per episode
        epsilon -- probability with which an action is chosen at random

        Outputs: 
        Q -- final Q-function
        policy -- final policy
        cumulative_rewards_history -- list of cumulative discounted rewards per episode
        '''

        nStates = self.mdp.nStates
        nActions = self.mdp.nActions
        discount = self.mdp.discount

        Q = initialQ.copy()
        policy = np.zeros(nStates, dtype=int)

        alpha = 0.1 # Learning rate
        
        cumulative_rewards_history = [] # New list to store rewards per episode

        for episode in range(nEpisodes):
            s = s0
            episode_cumulative_reward = 0
            current_discount_factor = 1.0 # For discounted reward calculation within episode

            for step in range(nSteps):
                # Epsilon-greedy action selection
                if np.random.rand() < epsilon:
                    action = np.random.randint(nActions)
                else:
                    # Choose action with highest Q-value for current state
                    action = np.argmax(Q[:, s])
                
                # Execute action and observe
                reward, nextState = self.sampleRewardAndNextState(s, action)
                
                # Q-learning update rule
                # Q(s,a) = Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
                max_Q_next = np.max(Q[:, nextState])
                Q[action, s] = Q[action, s] + alpha * (reward + discount * max_Q_next - Q[action, s])
                
                episode_cumulative_reward += current_discount_factor * reward
                current_discount_factor *= discount # Use MDP's discount for episode reward calculation
                
                s = nextState
                if s == self.mdp.nStates - 1: # If reached absorbing state (end state)
                    break
            cumulative_rewards_history.append(episode_cumulative_reward)
        
        # After training, extract the final policy
        policy = np.argmax(Q, axis=0)
            
        return [Q, policy, cumulative_rewards_history]

    def epsilonGreedyBandit(self,nIterations):
        '''Epsilon greedy algorithm for bandits (assume no discount factor).  Use epsilon = 1 / # of iterations.

        Inputs:
        nIterations -- # of arms that are pulled

        Outputs: 
        empiricalMeans -- empirical average of rewards for each arm (array of |A| entries)
        '''

        empiricalMeans = np.zeros(self.mdp.nActions)
        counts = np.zeros(self.mdp.nActions)
        rewards_sum = np.zeros(self.mdp.nActions)
        rewards_history = np.zeros(nIterations) # New: to store reward at each iteration

        for i in range(1, nIterations + 1):
            epsilon = 1.0 / i

            if np.random.rand() < epsilon:
                action = np.random.randint(self.mdp.nActions)
            else:
                # Handle ties by choosing randomly among the best
                max_mean = -np.inf
                if np.any(counts > 0):
                    max_mean = np.max(empiricalMeans)
                
                if max_mean == -np.inf or np.all(empiricalMeans == 0):
                    action = np.random.randint(self.mdp.nActions)
                else:
                    best_actions = np.where(empiricalMeans == max_mean)[0]
                    action = np.random.choice(best_actions)
            
            reward = self.sampleReward(self.mdp.R[action, 0]) 
            rewards_history[i-1] = reward # Store reward for current iteration
            
            counts[action] += 1
            rewards_sum[action] += reward
            
            empiricalMeans[action] = rewards_sum[action] / counts[action]

        return empiricalMeans, rewards_history # Return history as well

    def thompsonSamplingBandit(self,prior,nIterations,k=1):
        '''Thompson sampling algorithm for Bernoulli bandits (assume no discount factor)

        Inputs:
        prior -- initial beta distribution over the average reward of each arm (|A|x2 matrix such that prior[a,0] is the alpha hyperparameter for arm a and prior[a,1] is the beta hyperparameter for arm a)  
        nIterations -- # of arms that are pulled
        k -- # of sampled average rewards

        Outputs: 
        empiricalMeans -- empirical average of rewards for each arm (array of |A| entries)
        '''

        empiricalMeans = np.zeros(self.mdp.nActions)
        counts = np.zeros(self.mdp.nActions)
        rewards_sum = np.zeros(self.mdp.nActions)
        rewards_history = np.zeros(nIterations) # New: to store reward at each iteration
        
        # Initialize alpha and beta from the prior
        alpha = prior[:, 0].copy()
        beta = prior[:, 1].copy()

        for i in range(nIterations):
            sampled_thetas = np.zeros(self.mdp.nActions)
            for a in range(self.mdp.nActions):
                # Sample theta_a from Beta(alpha_a, beta_a)
                sampled_thetas[a] = np.random.beta(alpha[a], beta[a])
            
            # Choose the arm with the highest sampled theta
            action = np.argmax(sampled_thetas)
            
            # Sample reward for the chosen action
            reward = self.sampleReward(self.mdp.R[action, 0])
            rewards_history[i] = reward # Store reward for current iteration
            
            # Update alpha and beta
            if reward == 1:
                alpha[action] += 1
            else:
                beta[action] += 1
            
            # Update counts and rewards_sum for empiricalMeans
            counts[action] += 1
            rewards_sum[action] += reward
            
            # Update empirical means
            empiricalMeans[action] = rewards_sum[action] / counts[action] if counts[action] > 0 else 0

        return empiricalMeans, rewards_history # Return history as well

    def UCBbandit(self,nIterations):
        '''Upper confidence bound algorithm for bandits (assume no discount factor)

        Inputs:
        nIterations -- # of arms that are pulled

        Outputs: 
        empiricalMeans -- empirical average of rewards for each arm (array of |A| entries)
        '''

        empiricalMeans = np.zeros(self.mdp.nActions)
        counts = np.zeros(self.mdp.nActions)
        rewards_sum = np.zeros(self.mdp.nActions)
        rewards_history = np.zeros(nIterations) # New: to store reward at each iteration
        
        for t in range(1, nIterations + 1): # t is the current round number (1-indexed)
            ucb_values = np.zeros(self.mdp.nActions)
            
            for action in range(self.mdp.nActions):
                if counts[action] == 0:
                    # If an arm has not been pulled yet, pull it first
                    ucb_values[action] = np.inf 
                else:
                    # UCB1 formula: Q(a) + sqrt(2 * ln(t) / N(a))
                    ucb_values[action] = empiricalMeans[action] + np.sqrt(2 * np.log(t) / counts[action]) 

            # Choose the arm with the highest UCB value
            action = np.argmax(ucb_values)
            
            # Sample reward for the chosen action
            reward = self.sampleReward(self.mdp.R[action, 0])
            rewards_history[t-1] = reward # Store reward for current iteration
            
            # Update counts and rewards_sum
            counts[action] += 1
            rewards_sum[action] += reward
            
            # Update empirical means
            empiricalMeans[action] = rewards_sum[action] / counts[action]

        return empiricalMeans, rewards_history # Return history as well