# Developed by Emrullah Erce Dutkan

"""
Visualization Engine for Gradient Descent
==========================================
Comprehensive visualization tools including:
- 2D contour plots with optimization trajectories
- 3D surface plots with path visualization
- Gradient vector fields (quiver plots)
- Convergence analysis plots
- Learning rate comparison visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from typing import Callable, List, Optional, Tuple
import os

from .functions import OptimizationFunction
from .optimizers import OptimizationResult


class GradientDescentVisualizer:
    """
    Comprehensive visualization suite for gradient descent optimization.

    Provides multiple visualization methods:
    1. Contour plots with trajectory overlay
    2. 3D surface plots with optimization path
    3. Gradient vector fields showing descent direction
    4. Convergence plots (function value vs iteration)
    5. Learning rate comparison plots
    """

    def __init__(self, output_dir: str = "plots"):
        """
        Initialize visualizer.

        Parameters:
        -----------
        output_dir : str
            Directory to save generated plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        plt.style.use('seaborn-v0_8-darkgrid')
        self.colors = plt.cm.viridis(np.linspace(0, 1, 10))

    def plot_contour_with_trajectory(
        self,
        func: OptimizationFunction,
        result: OptimizationResult,
        x_range: Tuple[float, float] = (-5, 5),
        y_range: Tuple[float, float] = (-5, 5),
        levels: int = 30,
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Plot contour map with optimization trajectory.

        Parameters:
        -----------
        func : OptimizationFunction
            Objective function to visualize
        result : OptimizationResult
            Optimization result containing trajectory
        x_range : tuple
            Range for x-axis (min, max)
        y_range : tuple
            Range for y-axis (min, max)
        levels : int
            Number of contour levels
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        x = np.linspace(x_range[0], x_range[1], 300)
        y = np.linspace(y_range[0], y_range[1], 300)
        X, Y = np.meshgrid(x, y)

        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))

        contour = ax.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.6)
        contourf = ax.contourf(X, Y, Z, levels=levels, cmap='viridis', alpha=0.3)
        cbar = plt.colorbar(contourf, ax=ax)
        cbar.set_label('f(x, y)', fontsize=12)

        trajectory = result.trajectory
        ax.plot(trajectory[:, 0], trajectory[:, 1],
                'r-', linewidth=2, label='Trajectory', alpha=0.7)
        ax.plot(trajectory[:, 0], trajectory[:, 1],
                'ro', markersize=4, alpha=0.5)

        ax.plot(trajectory[0, 0], trajectory[0, 1],
                'g*', markersize=20, label='Start', zorder=5)
        ax.plot(trajectory[-1, 0], trajectory[-1, 1],
                'r*', markersize=20, label='End', zorder=5)

        if func.optimal_point is not None:
            ax.plot(func.optimal_point[0], func.optimal_point[1],
                    'w*', markersize=20, markeredgecolor='black',
                    markeredgewidth=2, label='Global Optimum', zorder=5)

        ax.set_xlabel('x', fontsize=14)
        ax.set_ylabel('y', fontsize=14)
        ax.set_title(title or f'{func.name} - Contour Plot with Trajectory', fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()

    def plot_3d_surface(
        self,
        func: OptimizationFunction,
        result: OptimizationResult,
        x_range: Tuple[float, float] = (-5, 5),
        y_range: Tuple[float, float] = (-5, 5),
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Plot 3D surface with optimization trajectory.

        Parameters:
        -----------
        func : OptimizationFunction
            Objective function
        result : OptimizationResult
            Optimization result
        x_range : tuple
            Range for x-axis
        y_range : tuple
            Range for y-axis
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save
        """
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x, y)

        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))

        surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.6,
                              edgecolor='none', antialiased=True)

        trajectory = result.trajectory
        trajectory_z = np.array([func(point) for point in trajectory])

        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory_z,
                'r-', linewidth=3, label='Trajectory', zorder=10)
        ax.scatter(trajectory[:, 0], trajectory[:, 1], trajectory_z,
                  c='red', s=50, alpha=0.8, zorder=11)

        ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory_z[0],
                  c='green', s=300, marker='*', label='Start',
                  edgecolors='black', linewidths=2, zorder=12)
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory_z[-1],
                  c='red', s=300, marker='*', label='End',
                  edgecolors='black', linewidths=2, zorder=12)

        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        ax.set_zlabel('f(x, y)', fontsize=12)
        ax.set_title(title or f'{func.name} - 3D Surface with Trajectory', fontsize=16)

        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
        ax.legend(fontsize=10)

        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()

    def plot_gradient_field(
        self,
        func: OptimizationFunction,
        result: Optional[OptimizationResult] = None,
        x_range: Tuple[float, float] = (-5, 5),
        y_range: Tuple[float, float] = (-5, 5),
        grid_density: int = 20,
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Plot gradient vector field (quiver plot).

        Shows the direction and magnitude of the gradient at each point.
        Arrows point in the direction of steepest ascent.

        Parameters:
        -----------
        func : OptimizationFunction
            Objective function
        result : OptimizationResult, optional
            If provided, overlay trajectory
        x_range : tuple
            Range for x-axis
        y_range : tuple
            Range for y-axis
        grid_density : int
            Number of grid points per axis
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        x = np.linspace(x_range[0], x_range[1], grid_density)
        y = np.linspace(y_range[0], y_range[1], grid_density)
        X, Y = np.meshgrid(x, y)

        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        Z = np.zeros_like(X)

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                point = np.array([X[i, j], Y[i, j]])
                grad = func.gradient(point)
                U[i, j] = -grad[0]
                V[i, j] = -grad[1]
                Z[i, j] = func(point)

        contourf = ax.contourf(X, Y, Z, levels=30, cmap='viridis', alpha=0.3)
        cbar = plt.colorbar(contourf, ax=ax)
        cbar.set_label('f(x, y)', fontsize=12)

        magnitude = np.sqrt(U**2 + V**2)
        quiver = ax.quiver(X, Y, U, V, magnitude, cmap='coolwarm',
                          scale=50, width=0.003, alpha=0.8)

        if result is not None:
            trajectory = result.trajectory
            ax.plot(trajectory[:, 0], trajectory[:, 1],
                   'r-', linewidth=2, label='Trajectory', alpha=0.9, zorder=10)
            ax.plot(trajectory[0, 0], trajectory[0, 1],
                   'g*', markersize=20, label='Start', zorder=11)
            ax.plot(trajectory[-1, 0], trajectory[-1, 1],
                   'r*', markersize=20, label='End', zorder=11)

        ax.set_xlabel('x', fontsize=14)
        ax.set_ylabel('y', fontsize=14)
        ax.set_title(title or f'{func.name} - Gradient Vector Field', fontsize=16)
        if result is not None:
            ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()

    def plot_convergence(
        self,
        result: OptimizationResult,
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Plot convergence diagnostics.

        Shows:
        1. Function value vs iteration
        2. Gradient norm vs iteration
        3. Learning rate vs iteration (if adaptive)

        Parameters:
        -----------
        result : OptimizationResult
            Optimization result
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        iterations = np.arange(len(result.values))

        axes[0, 0].plot(iterations, result.values, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Iteration', fontsize=12)
        axes[0, 0].set_ylabel('f(x)', fontsize=12)
        axes[0, 0].set_title('Function Value', fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].semilogy(iterations[:-1], result.gradients, 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Iteration', fontsize=12)
        axes[0, 1].set_ylabel('||∇f(x)||', fontsize=12)
        axes[0, 1].set_title('Gradient Norm (log scale)', fontsize=14)
        axes[0, 1].grid(True, alpha=0.3)

        if len(result.learning_rates) > 0:
            axes[1, 0].plot(iterations[:-1], result.learning_rates, 'g-', linewidth=2)
            axes[1, 0].set_xlabel('Iteration', fontsize=12)
            axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
            axes[1, 0].set_title('Learning Rate Schedule', fontsize=14)
            axes[1, 0].grid(True, alpha=0.3)

        step_sizes = np.linalg.norm(np.diff(result.trajectory, axis=0), axis=1)
        axes[1, 1].semilogy(iterations[:-1], step_sizes, 'm-', linewidth=2)
        axes[1, 1].set_xlabel('Iteration', fontsize=12)
        axes[1, 1].set_ylabel('Step Size', fontsize=12)
        axes[1, 1].set_title('Step Size (log scale)', fontsize=14)
        axes[1, 1].grid(True, alpha=0.3)

        fig.suptitle(title or 'Convergence Diagnostics', fontsize=16, y=1.00)
        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()

    def compare_learning_rates_plot(
        self,
        func: OptimizationFunction,
        results: List[OptimizationResult],
        learning_rates: List[float],
        x_range: Tuple[float, float] = (-5, 5),
        y_range: Tuple[float, float] = (-5, 5),
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Compare optimization trajectories for different learning rates.

        Parameters:
        -----------
        func : OptimizationFunction
            Objective function
        results : list of OptimizationResult
            Results for each learning rate
        learning_rates : list of float
            Learning rates used
        x_range : tuple
            Range for x-axis
        y_range : tuple
            Range for y-axis
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save
        """
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        x = np.linspace(x_range[0], x_range[1], 200)
        y = np.linspace(y_range[0], y_range[1], 200)
        X, Y = np.meshgrid(x, y)

        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))

        contourf = axes[0].contourf(X, Y, Z, levels=30, cmap='viridis', alpha=0.3)
        axes[0].contour(X, Y, Z, levels=30, cmap='viridis', alpha=0.6)

        colors = plt.cm.rainbow(np.linspace(0, 1, len(learning_rates)))

        for idx, (result, lr) in enumerate(zip(results, learning_rates)):
            trajectory = result.trajectory
            axes[0].plot(trajectory[:, 0], trajectory[:, 1],
                        '-', color=colors[idx], linewidth=2,
                        label=f'lr={lr:.4f} ({result.iterations} iter)',
                        alpha=0.8)
            axes[0].plot(trajectory[0, 0], trajectory[0, 1],
                        'o', color=colors[idx], markersize=8)

        if func.optimal_point is not None:
            axes[0].plot(func.optimal_point[0], func.optimal_point[1],
                        'w*', markersize=20, markeredgecolor='black',
                        markeredgewidth=2, label='Optimum', zorder=10)

        axes[0].set_xlabel('x', fontsize=12)
        axes[0].set_ylabel('y', fontsize=12)
        axes[0].set_title('Trajectories Comparison', fontsize=14)
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

        for idx, (result, lr) in enumerate(zip(results, learning_rates)):
            iterations = np.arange(len(result.values))
            axes[1].semilogy(iterations, result.values,
                           '-', color=colors[idx], linewidth=2,
                           label=f'lr={lr:.4f}', alpha=0.8)

        axes[1].set_xlabel('Iteration', fontsize=12)
        axes[1].set_ylabel('f(x)', fontsize=12)
        axes[1].set_title('Convergence Comparison (log scale)', fontsize=14)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(title or f'{func.name} - Learning Rate Comparison', fontsize=16)
        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()

    def plot_saddle_point_demonstration(
        self,
        func: OptimizationFunction,
        results: List[OptimizationResult],
        initial_points: List[np.ndarray],
        x_range: Tuple[float, float] = (-3, 3),
        y_range: Tuple[float, float] = (-3, 3),
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Demonstrate saddle point behavior with multiple starting points.

        Parameters:
        -----------
        func : OptimizationFunction
            Objective function (typically with saddle point)
        results : list of OptimizationResult
            Results from different initial points
        initial_points : list of np.ndarray
            Starting points used
        x_range : tuple
            Range for x-axis
        y_range : tuple
            Range for y-axis
        title : str, optional
            Plot title
        save_name : str, optional
            Filename to save
        """
        fig = plt.figure(figsize=(16, 6))

        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122, projection='3d')

        x = np.linspace(x_range[0], x_range[1], 200)
        y = np.linspace(y_range[0], y_range[1], 200)
        X, Y = np.meshgrid(x, y)

        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))

        contourf = ax1.contourf(X, Y, Z, levels=30, cmap='RdBu_r', alpha=0.5)
        contour = ax1.contour(X, Y, Z, levels=30, cmap='RdBu_r', alpha=0.8)
        plt.colorbar(contourf, ax=ax1)

        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

        for idx, (result, init_point) in enumerate(zip(results, initial_points)):
            trajectory = result.trajectory
            ax1.plot(trajectory[:, 0], trajectory[:, 1],
                    '-', color=colors[idx], linewidth=2,
                    label=f'Start: ({init_point[0]:.1f}, {init_point[1]:.1f})',
                    alpha=0.8)
            ax1.plot(trajectory[0, 0], trajectory[0, 1],
                    'o', color=colors[idx], markersize=10)
            ax1.plot(trajectory[-1, 0], trajectory[-1, 1],
                    '*', color=colors[idx], markersize=15)

            trajectory_z = np.array([func(point) for point in trajectory])
            ax2.plot(trajectory[:, 0], trajectory[:, 1], trajectory_z,
                    '-', color=colors[idx], linewidth=2, alpha=0.8)

        ax2.plot_surface(X, Y, Z, cmap='RdBu_r', alpha=0.3, edgecolor='none')

        ax1.plot(0, 0, 'k*', markersize=20, markeredgecolor='yellow',
                markeredgewidth=2, label='Saddle Point')
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('y', fontsize=12)
        ax1.set_title('Saddle Point Behavior (Contour)', fontsize=14)
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel('x', fontsize=10)
        ax2.set_ylabel('y', fontsize=10)
        ax2.set_zlabel('f(x, y)', fontsize=10)
        ax2.set_title('Saddle Point (3D Surface)', fontsize=14)

        fig.suptitle(title or 'Saddle Point Demonstration', fontsize=16)
        plt.tight_layout()

        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=300, bbox_inches='tight')
            print(f"Saved: {save_name}")

        plt.show()
