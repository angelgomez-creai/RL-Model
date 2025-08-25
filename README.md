# Reinforcement Learning Agent

This project implements a reinforcement learning (RL) agent trained using policy gradient methods to solve environments like those in the [Procgen Benchmark](https://github.com/openai/procgen). The agent learns to make decisions by interacting with an environment, receiving observations and rewards, and improving its behavior over time.

## What is Reinforcement Learning?

Reinforcement learning is a branch of machine learning where an agent learns to make decisions by trial and error. The goal is to maximize the total reward over time by choosing the best actions in a given environment.

## Key concepts:

- **Agent**: Learns to act in an environment.  
- **Environment**: Consists of the "map" with which the agent can interact.  
- **Policy**: The **strategy** used by the agent to select actions. Generally speaking, this is what we aim to train. It receives a state of the environment and returns an action.  
- **Reward**: A scalar signal that guides learning.

## CoinRun

**CoinRun** is one of the available environments in Procgen. One of the advantages of Procgen is that it can generate multiple different maps procedurally, which improves the agent's ability to learn from different configurations of the environment.

It consists of a platform-like game, with available actions such as jumping or moving left and right. There are also multiple obstacles, some static and others mobile.

The objective is to reach a **coin** available in each map.


## Algorithms Used

This implementation uses a **policy-based method**, such as:
- Advantage Actor-Critic (A2C)
- **Entropy regularization** to encourage exploration and prevent premature convergence

The **Actor-Critic** method makes use of an actor, which predicts the best action for each state — it is the agent itself. In addition, it uses a **critic**, a separate neural network that tries to predict the long-term reward of the action taken.


## Tests

An arquitecture consisting in a CNN to process the visual input, 2 LSTM to the model be capable of learn sequences and a final MLP in order to predict the outputs was implemented.

It gives some very satisfy results, with the model able to learn in few episodes most of the game, although it struggles to learn how to evade the obstacles or enemies.

<table>
    <tr>
        <td><img src="visuals/episode_0.gif" width="80%" /></td>
        <td><img src="visuals/episode_860.gif" width="80%" /></td>
    </tr>
    <tr>
        <td align="center"><em>First Episode</em></td>
        <td align="center"><em>Episode 860th</em></td>
  </tr>
</table>


## Requirements

- `torch`
- `gymnasium`
- `procgen` (for CoinRun or other environments)