#!/usr/bin/env python3
"""Implementation of the Basic Iterative Method (BIM) attack.

Reference:
    Kurakin, A., Goodfellow, I., & Bengio, S. (2017).
    International Conference on Learning Representations (ICLR) Workshop.
"""

import torch

class BIM:
    """Implementation of the Basic Iterative Method (BIM) attack."""
    def __init__(self, model, eps=0.3, alpha=0.01, steps=10,
                 clip_min=0.0, clip_max=1.0):
        """Initialize the BIM attack.
        
        Args:
            model: The model to attack
            eps: Maximum perturbation
            alpha: Step size for each iteration
            steps: Number of iterations
            clip_min: Minimum value for the adversarial example
            clip_max: Maximum value for the adversarial example
        """
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.clip_min = clip_min
        self.clip_max = clip_max
    def perturb(self, x, y):
        """Generate adversarial examples using BIM."""
        Args:
            x: Input samples (batch)
            y: Target labels (batch)
        Returns:
            Adversarial examples
        self.model.eval()
        x_adv = x.clone().detach()
        for _ in range(self.steps):
            x_adv.requires_grad_(True)
            outputs = self.model(x_adv)
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(outputs, y)
            self.model.zero_grad()
            loss.backward()
            with torch.no_grad():
                grad_sign = x_adv.grad.sign()
                x_adv = x_adv + self.alpha * grad_sign
                x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
                x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)
        return x_adv
    def attack(self, x, y):
        Perform the BIM attack.
        Args:
            x: Input samples (batch)
            y: Target labels (batch)
        Returns:
            Tuple of (original samples, adversarial examples, adversarial predictions)
        x_adv = self.perturb(x, y)
        with torch.no_grad():
            adv_outputs = self.model(x_adv)
            adv_preds = torch.argmax(adv_outputs, 1)
        return x, x_adv, adv_preds
