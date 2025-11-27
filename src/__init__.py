# Developed by Emrullah Erce Dutkan

"""
Advanced Gradient Descent Visualizer
=====================================
A comprehensive toolkit for visualizing and analyzing gradient descent optimization.

Author: Emrullah Erce Dutkan
"""

from .functions import (
    OptimizationFunction,
    QuadraticFunction,
    RosenbrockFunction,
    HimmelblauFunction,
    BealeFunction,
    SaddleFunction,
    get_function,
    verify_gradient
)

from .optimizers import (
    GradientDescentOptimizer,
    AdaptiveGradientDescent,
    OptimizationResult,
    compare_learning_rates
)

try:
    from .visualizer import GradientDescentVisualizer
    _VISUALIZER_AVAILABLE = True
except ImportError:
    _VISUALIZER_AVAILABLE = False
    GradientDescentVisualizer = None

__version__ = "1.0.0"
__author__ = "Emrullah Erce Dutkan"

__all__ = [
    'OptimizationFunction',
    'QuadraticFunction',
    'RosenbrockFunction',
    'HimmelblauFunction',
    'BealeFunction',
    'SaddleFunction',
    'get_function',
    'verify_gradient',
    'GradientDescentOptimizer',
    'AdaptiveGradientDescent',
    'OptimizationResult',
    'compare_learning_rates',
    'GradientDescentVisualizer'
]
