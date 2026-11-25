import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from tqdm import tqdm
import seaborn as sns
import os
import random
import matplotlib.pyplot as plt
import matplotlib
matplotlib.style.use('fivethirtyeight') 
SEED = 0

random.seed(SEED)
np.random.seed(SEED)

class Environment:

    def __init__(self, nbr_bandits, probs = []):
        self.probs = probs #success probabilities for each bandit
        self.nbr_bandits = nbr_bandits
           
            
    def step(self, action):
        # Pull arm and get stochastic reward (1 for success, 0 for failure)
            return 1 if (np.random.random()  < self.probs[action]) else 0
    
    def brandits(self):
        # print the brandits probabilites 
        for i in range(self.nbr_bandits):
            print ("Bandit #{} = {}% success rate ".format(i,self.probs[i] *100))
nbr_bandits = 10
probs = []
for i in range(nbr_bandits):
    probs.append(random.random()) 
    
env = Environment(nbr_bandits, probs) 
class Agent:
    def __init__(self, nbr_action, epsilon = 0.1):
        self.nbr_action = nbr_action # number of total actions the agent is allowed to do 
        self.epsilon = epsilon # Represent the threshold, Based on it the Agent will know how much it can exploit per round and how much it can explore
        self.n = [0]*nbr_action # The number each action the agent did
        self.Q = [0]*nbr_action # value Q(a)
        
    def Q_value(self, action, reward):
        # Update Q action-value given (action, reward)
        self.n[action] += 1
        self.Q[action] += (1.0/self.n[action]) * (reward - self.Q[action])
        
    def act(self):
        # Epsilon-greedy policy
        
        # explore
        if np.random.random() < self.epsilon: 
            return np.random.randint(self.nbr_action)
        # exploit
        else: 
            return self.Q.index(max(self.Q))
episodes = 10000
agent = Agent(nbr_bandits)  
actions, rewards = [], []
for episode in tqdm(range(episodes)):
    action = agent.act() # sample policy
    reward = env.step(action) # take step + get reward
    agent.Q_value(action, reward) # update Q
    actions.append(action)
    rewards.append(reward)
#     print("Running multi-armed bandits with Action = {}, Reward obtained = {}".format(action, reward))
env.brandits()
print('Total rewards earned is {} out 10000'.format(sum(rewards)))
plt.figure(figsize = (20, 10))

ax = pd.DataFrame(actions).value_counts().plot(kind='barh')
for index, value in enumerate(pd.DataFrame(actions).value_counts()):
    ax.text(value, index, str(value))
df = pd.DataFrame({"The Estimated Rewards Qt(a)" : agent.Q,
                   "The Expected Rewards Q*(a)" : probs})
df.plot(kind="bar",figsize = (20,10))
plt.title("Comparing the The Estimated Rewards to Expexted Rewards")
plt.xlabel("Bandits")
plt.ylabel("Brandits probabilites ")
acc_rewards = []
for i in range(episodes):
    if i == 0 :
        acc_rewards.append(0)
    else:
        acc_rewards.append(sum(rewards[:i])/i)

df = pd.DataFrame({"steps" : range(episodes) ,
                   "Average Rewards" : acc_rewards})
df.plot(x = 'steps',y ='Average Rewards',figsize = (20,10))
plt.title("Average Rewards per step")
plt.xlabel("Steps")
plt.ylabel("Average Rewards")
optimal_action = np.argmax(probs)

acc_rewards = []
for i in range(episodes):
    if i == 0:
        acc_rewards.append(0)
    else:
        acc_rewards.append(
            100 * sum(
                action == optimal_action
                for action in actions[:i]
            ) / i
        )

df = pd.DataFrame({"steps" : range(episodes) ,
                   "% Optimal Action" : acc_rewards})
df.plot(x = 'steps',y ='% Optimal Action',figsize = (20,10))
plt.title("% Optimal Action per step")
plt.xlabel("Steps")
plt.ylabel("% Optimal Action")
plt.ylim(0, 100)
plt.show()