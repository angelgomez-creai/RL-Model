# Reinforcement Learning Agent

This project implements a reinforcement learning (RL) agent trained using policy gradient methods to solve environments like those in the [Procgen Benchmark](https://github.com/openai/procgen). The agent learns to make decisions by interacting with an environment, receiving observations and rewards, and improving its behavior over time.

## What is Reinforcement Learning?

Reinforcement learning is a branch of machine learning where an agent learns to make decisions by trial and error. The goal is to maximize the total reward over time by choosing the best actions in a given environment.

Key concepts:
- **Agent**: Learns to act in an environment.
- **Environment**: Consist in the "map" which the agent can interact to.
- **Policy**: The `strategy` used by the agent to select actions, general speaking, this is what we aim to train, it receives and state of the environment and returns the action.
- **Reward**: A scalar signal that guides learning.

## CoinRun

Coin run is one of the avalaible environments in Procgen, one of the advantage of Procgen, is that it can create multiple different maps generativily, which improves the ability of the agent to learn from differents dipositions of the map.

It consist in a platform alike game, with avalaible actions like jump, or move right and left. Also there are multiple obstacles around, some statics others mobile.

The objective is to reach a **coin** avalaible in each map.

## Algorithms Used

This implementation uses a **policy-based method**, such as:
- Advantage Actor-Critic (A2C), Proximal Policy Optimization (PPO)
- **Entropy regularization** to encourage exploration and prevent premature convergence

The actor critic method makes use of an actor, which predicts the best action per state. Is the agent itself. Plus a critic, a separate neural network which tries to predict the reward in long term of the action taked.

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