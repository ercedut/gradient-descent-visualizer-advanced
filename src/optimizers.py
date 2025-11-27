# Developed by Emrullah Erce Dutkan

"""
Gradient Descent Optimization Algorithms
=========================================
Implementation of various gradient descent variants including:
- Vanilla Gradient Descent
- Momentum-based Gradient Descent
- Nesterov Accelerated Gradient
- Adaptive learning rate schemes
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    trajectory: np.ndarray
    values: np.ndarray
    gradients: np.ndarray
    learning_rates: np.ndarray
    converged: bool
    iterations: int
    final_point: np.ndarray
    final_value: float


class GradientDescentOptimizer:
    """
    Gradient Descent Optimizer with multiple variants.

    The basic update rule is:
        x_{k+1} = x_k - α_k ∇f(x_k)

    where:
        x_k: current parameter vector
        α_k: learning rate at iteration k
        ∇f(x_k): gradient of objective function at x_k

    Convergence Conditions:
    - Convex functions: Converges to global minimum with appropriate learning rate
    - Non-convex functions: Converges to local minimum or saddle point
    - Learning rate requirements: 0 < α < 2/L where L is Lipschitz constant

    Stopping Criteria:
    1. Gradient norm below tolerance: ||∇f(x)|| < ε
    2. Step size below tolerance: ||x_{k+1} - x_k|| < ε
    3. Maximum iterations reached
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        momentum: float = 0.0,
        nesterov: bool = False,
        decay_rate: float = 0.0,
        decay_steps: int = 100
    ):
        """
        Initialize optimizer.

        Parameters:
        -----------
        learning_rate : float
            Initial step size (α)
        max_iterations : int
            Maximum number of iterations
        tolerance : float
            Convergence tolerance for gradient norm
        momentum : float
            Momentum coefficient (β ∈ [0, 1))
            Update becomes: v_{k+1} = β*v_k + ∇f(x_k)
                           x_{k+1} = x_k - α*v_{k+1}
        nesterov : bool
            Use Nesterov momentum (look-ahead gradient)
        decay_rate : float
            Learning rate decay factor
            α_k = α_0 * (1 - decay_rate)^(k / decay_steps)
        decay_steps : int
            Number of steps for one decay period
        """
        self.initial_learning_rate = learning_rate
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.momentum = momentum
        self.nesterov = nesterov
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps

        self.velocity = None
        self.iteration = 0

    def _update_learning_rate(self):
        """Apply learning rate decay schedule."""
        if self.decay_rate > 0.0:
            decay_factor = (1.0 - self.decay_rate) ** (self.iteration / self.decay_steps)
            self.learning_rate = self.initial_learning_rate * decay_factor

    def _initialize_momentum(self, x: np.ndarray):
        """Initialize momentum velocity vector."""
        if self.momentum > 0.0 and self.velocity is None:
            self.velocity = np.zeros_like(x)

    def optimize(
        self,
        func: Callable[[np.ndarray], float],
        grad_func: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        verbose: bool = False
    ) -> OptimizationResult:
        """
        Run gradient descent optimization.

        Parameters:
        -----------
        func : callable
            Objective function f: R^n → R
        grad_func : callable
            Gradient function ∇f: R^n → R^n
        x0 : np.ndarray
            Initial point
        verbose : bool
            Print progress information

        Returns:
        --------
        OptimizationResult
            Complete optimization trajectory and statistics
        """
        x = x0.copy()
        self._initialize_momentum(x)

        trajectory = [x.copy()]
        values = [func(x)]
        gradients = []
        learning_rates = []

        converged = False

        for self.iteration in range(self.max_iterations):
            if self.momentum > 0.0:
                if self.nesterov:
                    x_lookahead = x - self.momentum * self.velocity
                    grad = grad_func(x_lookahead)
                else:
                    grad = grad_func(x)

                self.velocity = self.momentum * self.velocity + grad
                step = self.velocity
            else:
                grad = grad_func(x)
                step = grad

            self._update_learning_rate()

            x_new = x - self.learning_rate * step

            grad_norm = np.linalg.norm(grad)
            step_size = np.linalg.norm(x_new - x)

            trajectory.append(x_new.copy())
            values.append(func(x_new))
            gradients.append(grad_norm)
            learning_rates.append(self.learning_rate)

            if verbose and self.iteration % 50 == 0:
                print(f"Iter {self.iteration:4d}: f(x) = {values[-1]:12.6f}, "
                      f"||∇f|| = {grad_norm:10.6e}, lr = {self.learning_rate:.6f}")

            if grad_norm < self.tolerance:
                converged = True
                if verbose:
                    print(f"\nConverged: Gradient norm {grad_norm:.2e} < {self.tolerance}")
                break

            if step_size < self.tolerance:
                converged = True
                if verbose:
                    print(f"\nConverged: Step size {step_size:.2e} < {self.tolerance}")
                break

            if not np.isfinite(values[-1]):
                if verbose:
                    print(f"\nDiverged: Non-finite value encountered")
                break

            x = x_new

        return OptimizationResult(
            trajectory=np.array(trajectory),
            values=np.array(values),
            gradients=np.array(gradients),
            learning_rates=np.array(learning_rates),
            converged=converged,
            iterations=self.iteration + 1,
            final_point=x,
            final_value=values[-1]
        )


class AdaptiveGradientDescent:
    """
    Adaptive Gradient Descent with automatic learning rate adjustment.

    Uses backtracking line search to find appropriate step size.
    The Armijo condition ensures sufficient decrease:
        f(x - α∇f) ≤ f(x) - c₁ α ||∇f||²

    where c₁ ∈ (0, 1) is typically 1e-4.
    """

    def __init__(
        self,
        initial_learning_rate: float = 1.0,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        armijo_constant: float = 1e-4,
        backtrack_factor: float = 0.5,
        max_backtrack: int = 20
    ):
        """
        Initialize adaptive optimizer.

        Parameters:
        -----------
        initial_learning_rate : float
            Starting learning rate for line search
        max_iterations : int
            Maximum number of iterations
        tolerance : float
            Convergence tolerance
        armijo_constant : float
            Armijo condition constant c₁
        backtrack_factor : float
            Factor to reduce learning rate during backtracking
        max_backtrack : int
            Maximum backtracking steps per iteration
        """
        self.initial_learning_rate = initial_learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.armijo_constant = armijo_constant
        self.backtrack_factor = backtrack_factor
        self.max_backtrack = max_backtrack

    def _line_search(
        self,
        func: Callable,
        x: np.ndarray,
        grad: np.ndarray,
        fx: float
    ) -> float:
        """
        Backtracking line search satisfying Armijo condition.

        Returns:
        --------
        alpha : float
            Acceptable step size
        """
        alpha = self.initial_learning_rate
        grad_norm_sq = np.dot(grad, grad)

        for _ in range(self.max_backtrack):
            x_new = x - alpha * grad
            fx_new = func(x_new)

            if fx_new <= fx - self.armijo_constant * alpha * grad_norm_sq:
                return alpha

            alpha *= self.backtrack_factor

        return alpha

    def optimize(
        self,
        func: Callable[[np.ndarray], float],
        grad_func: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        verbose: bool = False
    ) -> OptimizationResult:
        """Run adaptive gradient descent with line search."""
        x = x0.copy()

        trajectory = [x.copy()]
        values = [func(x)]
        gradients = []
        learning_rates = []

        converged = False

        for iteration in range(self.max_iterations):
            fx = values[-1]
            grad = grad_func(x)
            grad_norm = np.linalg.norm(grad)

            alpha = self._line_search(func, x, grad, fx)

            x_new = x - alpha * grad

            trajectory.append(x_new.copy())
            values.append(func(x_new))
            gradients.append(grad_norm)
            learning_rates.append(alpha)

            if verbose and iteration % 50 == 0:
                print(f"Iter {iteration:4d}: f(x) = {values[-1]:12.6f}, "
                      f"||∇f|| = {grad_norm:10.6e}, lr = {alpha:.6f}")

            if grad_norm < self.tolerance:
                converged = True
                if verbose:
                    print(f"\nConverged: Gradient norm {grad_norm:.2e} < {self.tolerance}")
                break

            x = x_new

        return OptimizationResult(
            trajectory=np.array(trajectory),
            values=np.array(values),
            gradients=np.array(gradients),
            learning_rates=np.array(learning_rates),
            converged=converged,
            iterations=iteration + 1,
            final_point=x,
            final_value=values[-1]
        )


def compare_learning_rates(
    func: Callable,
    grad_func: Callable,
    x0: np.ndarray,
    learning_rates: List[float],
    max_iterations: int = 500,
    **kwargs
) -> List[OptimizationResult]:
    """
    Compare optimization performance across different learning rates.

    Parameters:
    -----------
    func : callable
        Objective function
    grad_func : callable
        Gradient function
    x0 : np.ndarray
        Initial point
    learning_rates : list of float
        Learning rates to compare
    max_iterations : int
        Maximum iterations per run

    Returns:
    --------
    results : list of OptimizationResult
        Results for each learning rate
    """
    results = []

    for lr in learning_rates:
        optimizer = GradientDescentOptimizer(
            learning_rate=lr,
            max_iterations=max_iterations,
            **kwargs
        )
        result = optimizer.optimize(func, grad_func, x0, verbose=False)
        results.append(result)

    return results
