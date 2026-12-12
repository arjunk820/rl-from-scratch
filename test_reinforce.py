"""Small checks for your TODOs. Run: pytest test_reinforce.py"""
import pytest
import torch

from reinforce import Policy, discounted_returns


def test_discounted_returns_example():
    assert discounted_returns([1, 1, 1], 0.5) == pytest.approx([1.75, 1.5, 1.0])


def test_discounted_returns_no_discount_is_reward_to_go():
    assert discounted_returns([1, 2, 3], 1.0) == pytest.approx([6, 5, 3])


def test_policy_outputs_one_logit_per_action():
    policy = Policy(obs_dim=4, n_actions=2)
    assert policy(torch.zeros(4)).shape == (2,)


def test_act_returns_valid_action_and_differentiable_log_prob():
    policy = Policy(obs_dim=4, n_actions=2)
    action, log_prob = policy.act(torch.zeros(4))
    assert action in (0, 1)
    assert log_prob.item() <= 0  # log of a probability is never positive
    assert log_prob.requires_grad  # gradients must flow back into the network
