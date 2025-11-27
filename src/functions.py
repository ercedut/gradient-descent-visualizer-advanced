# Developed by Emrullah Erce Dutkan

"""
Optimization Test Functions
============================
This module implements classical optimization test functions from scratch,
including their analytical gradients and Hessians.
"""

import numpy as np
from typing import Callable, Tuple


class OptimizationFunction:
    """Base class for optimization test functions."""

    def __init__(self):
        self.name = "Base Function"
        self.optimal_point = None
        self.optimal_value = None

    def __call__(self, x: np.ndarray) -> float:
        """Evaluate function at point x."""
        raise NotImplementedError

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Compute analytical gradient at point x."""
        raise NotImplementedError

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Compute analytical Hessian matrix at point x."""
        raise NotImplementedError


class QuadraticFunction(OptimizationFunction):
    """
    Simple Quadratic Function: f(x, y) = x^2 + y^2

    This is the simplest convex function with a unique global minimum at (0, 0).

    Mathematical Properties:
    - Gradient: ∇f = [2x, 2y]^T
    - Hessian: H = [[2, 0], [0, 2]]
    - Condition number: κ = 1 (perfectly conditioned)
    """

    def __init__(self):
        super().__init__()
        self.name = "Quadratic Function"
        self.optimal_point = np.array([0.0, 0.0])
        self.optimal_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return x[0]**2 + x[1]**2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.array([2.0 * x[0], 2.0 * x[1]])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return np.array([[2.0, 0.0], [0.0, 2.0]])


class RosenbrockFunction(OptimizationFunction):
    """
    Rosenbrock Function: f(x, y) = (a - x)^2 + b(y - x^2)^2

    Default parameters: a = 1, b = 100

    The Rosenbrock function is a non-convex function used as a performance test
    for optimization algorithms. The global minimum is inside a long, narrow,
    parabolic shaped flat valley.

    Mathematical Properties:
    - Global minimum: (a, a^2) = (1, 1) with f(1, 1) = 0
    - Gradient: ∇f = [-2(a - x) - 4bx(y - x^2), 2b(y - x^2)]^T
    - The function has a narrow valley that makes it challenging for optimization
    - Condition number is very high near the optimum
    """

    def __init__(self, a: float = 1.0, b: float = 100.0):
        super().__init__()
        self.name = "Rosenbrock Function"
        self.a = a
        self.b = b
        self.optimal_point = np.array([a, a**2])
        self.optimal_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return (self.a - x[0])**2 + self.b * (x[1] - x[0]**2)**2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        dx = -2.0 * (self.a - x[0]) - 4.0 * self.b * x[0] * (x[1] - x[0]**2)
        dy = 2.0 * self.b * (x[1] - x[0]**2)
        return np.array([dx, dy])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        h11 = 2.0 - 4.0 * self.b * (x[1] - x[0]**2) + 8.0 * self.b * x[0]**2
        h12 = -4.0 * self.b * x[0]
        h21 = h12
        h22 = 2.0 * self.b
        return np.array([[h11, h12], [h21, h22]])


class HimmelblauFunction(OptimizationFunction):
    """
    Himmelblau Function: f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2

    A multi-modal function used to test optimization algorithms.
    It has four identical local minima.

    Mathematical Properties:
    - Four global minima:
        f(3.0, 2.0) = 0.0
        f(-2.805118, 3.131312) = 0.0
        f(-3.779310, -3.283186) = 0.0
        f(3.584428, -1.848126) = 0.0
    - One local maximum: f(-0.270845, -0.923039) ≈ 181.617
    - Gradient: Complex expression requiring chain rule
    - Non-convex with multiple saddle points
    """

    def __init__(self):
        super().__init__()
        self.name = "Himmelblau Function"
        self.optimal_points = [
            np.array([3.0, 2.0]),
            np.array([-2.805118, 3.131312]),
            np.array([-3.779310, -3.283186]),
            np.array([3.584428, -1.848126])
        ]
        self.optimal_point = self.optimal_points[0]
        self.optimal_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return (x[0]**2 + x[1] - 11.0)**2 + (x[0] + x[1]**2 - 7.0)**2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        term1 = x[0]**2 + x[1] - 11.0
        term2 = x[0] + x[1]**2 - 7.0

        dx = 4.0 * x[0] * term1 + 2.0 * term2
        dy = 2.0 * term1 + 4.0 * x[1] * term2

        return np.array([dx, dy])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        term1 = x[0]**2 + x[1] - 11.0
        term2 = x[0] + x[1]**2 - 7.0

        h11 = 12.0 * x[0]**2 + 4.0 * term1 + 2.0
        h12 = 4.0 * x[0] + 4.0 * x[1]
        h21 = h12
        h22 = 12.0 * x[1]**2 + 4.0 * term2 + 2.0

        return np.array([[h11, h12], [h21, h22]])


class BealeFunction(OptimizationFunction):
    """
    Beale Function: f(x, y) = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2

    A multimodal function with steep ridges and valleys.

    Mathematical Properties:
    - Global minimum: (3, 0.5) with f(3, 0.5) = 0
    - Search domain: -4.5 ≤ x, y ≤ 4.5
    - Characterized by narrow valleys
    """

    def __init__(self):
        super().__init__()
        self.name = "Beale Function"
        self.optimal_point = np.array([3.0, 0.5])
        self.optimal_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        t1 = (1.5 - x[0] + x[0] * x[1])**2
        t2 = (2.25 - x[0] + x[0] * x[1]**2)**2
        t3 = (2.625 - x[0] + x[0] * x[1]**3)**2
        return t1 + t2 + t3

    def gradient(self, x: np.ndarray) -> np.ndarray:
        a1 = 1.5 - x[0] + x[0] * x[1]
        a2 = 2.25 - x[0] + x[0] * x[1]**2
        a3 = 2.625 - x[0] + x[0] * x[1]**3

        dx = 2.0 * a1 * (-1.0 + x[1]) + \
             2.0 * a2 * (-1.0 + x[1]**2) + \
             2.0 * a3 * (-1.0 + x[1]**3)

        dy = 2.0 * a1 * x[0] + \
             2.0 * a2 * 2.0 * x[0] * x[1] + \
             2.0 * a3 * 3.0 * x[0] * x[1]**2

        return np.array([dx, dy])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        a1 = 1.5 - x[0] + x[0] * x[1]
        a2 = 2.25 - x[0] + x[0] * x[1]**2
        a3 = 2.625 - x[0] + x[0] * x[1]**3

        h11 = 2.0 * (-1.0 + x[1])**2 + \
              2.0 * (-1.0 + x[1]**2)**2 + \
              2.0 * (-1.0 + x[1]**3)**2

        h12 = 2.0 * ((-1.0 + x[1]) + a1) + \
              2.0 * (2.0 * x[1] * (-1.0 + x[1]**2) + 2.0 * x[0] * x[1]) + \
              2.0 * (3.0 * x[1]**2 * (-1.0 + x[1]**3) + 3.0 * x[0] * x[1]**2)

        h21 = h12

        h22 = 2.0 * x[0]**2 + \
              2.0 * (2.0 * x[0])**2 + 4.0 * a2 * 2.0 * x[0] + \
              2.0 * (3.0 * x[0] * x[1])**2 + 6.0 * a3 * 3.0 * x[0]

        return np.array([[h11, h12], [h21, h22]])


class SaddleFunction(OptimizationFunction):
    """
    Saddle Point Function: f(x, y) = x^2 - y^2

    A hyperbolic paraboloid that demonstrates saddle point behavior.

    Mathematical Properties:
    - Saddle point at (0, 0)
    - Gradient: ∇f = [2x, -2y]^T
    - Hessian: H = [[2, 0], [0, -2]]
    - Eigenvalues: λ₁ = 2, λ₂ = -2 (indefinite matrix)
    """

    def __init__(self):
        super().__init__()
        self.name = "Saddle Function"
        self.optimal_point = np.array([0.0, 0.0])
        self.optimal_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return x[0]**2 - x[1]**2

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.array([2.0 * x[0], -2.0 * x[1]])

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return np.array([[2.0, 0.0], [0.0, -2.0]])


def get_function(name: str) -> OptimizationFunction:
    """
    Factory function to create optimization function instances.

    Parameters:
    -----------
    name : str
        Name of the function ('quadratic', 'rosenbrock', 'himmelblau',
        'beale', 'saddle')

    Returns:
    --------
    OptimizationFunction
        Instance of the requested function
    """
    functions = {
        'quadratic': QuadraticFunction,
        'rosenbrock': RosenbrockFunction,
        'himmelblau': HimmelblauFunction,
        'beale': BealeFunction,
        'saddle': SaddleFunction
    }

    name_lower = name.lower()
    if name_lower not in functions:
        raise ValueError(f"Unknown function: {name}. Available: {list(functions.keys())}")

    return functions[name_lower]()


def verify_gradient(func: OptimizationFunction, x: np.ndarray,
                   epsilon: float = 1e-7) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Verify analytical gradient using finite differences.

    Parameters:
    -----------
    func : OptimizationFunction
        Function to verify
    x : np.ndarray
        Point at which to verify gradient
    epsilon : float
        Finite difference step size

    Returns:
    --------
    analytical : np.ndarray
        Analytical gradient
    numerical : np.ndarray
        Numerical gradient (finite differences)
    error : float
        Relative error between analytical and numerical gradients
    """
    analytical = func.gradient(x)
    numerical = np.zeros_like(x)

    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon

        numerical[i] = (func(x_plus) - func(x_minus)) / (2.0 * epsilon)

    error = np.linalg.norm(analytical - numerical) / (np.linalg.norm(analytical) + 1e-10)

    return analytical, numerical, error
