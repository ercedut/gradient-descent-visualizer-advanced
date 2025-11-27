# Developed by Emrullah Erce Dutkan

"""
Interactive CLI for Advanced Gradient Descent Visualizer
=========================================================
Main entry point with interactive menu system for:
- Function selection
- Learning rate configuration
- Iteration control
- Visualization type selection
- Comparison modes
"""

import numpy as np
import sys
from typing import Optional

from src.functions import get_function, verify_gradient
from src.optimizers import (
    GradientDescentOptimizer,
    AdaptiveGradientDescent,
    compare_learning_rates
)
from src.visualizer import GradientDescentVisualizer


class InteractiveCLI:
    """Interactive command-line interface for gradient descent visualization."""

    def __init__(self):
        self.visualizer = GradientDescentVisualizer()
        self.functions = ['quadratic', 'rosenbrock', 'himmelblau', 'beale', 'saddle']
        self.current_function = None
        self.current_result = None

    def print_header(self):
        """Print application header."""
        print("\n" + "=" * 80)
        print(" " * 15 + "ADVANCED GRADIENT DESCENT VISUALIZER")
        print(" " * 20 + "Developed by Emrullah Erce Dutkan")
        print("=" * 80 + "\n")

    def print_menu(self):
        """Print main menu."""
        print("\n" + "-" * 80)
        print("MAIN MENU")
        print("-" * 80)
        print("1. Select Optimization Function")
        print("2. Run Gradient Descent")
        print("3. Visualize Results")
        print("4. Compare Learning Rates")
        print("5. Demonstrate Saddle Point")
        print("6. Verify Gradient Implementation")
        print("7. Show Function Information")
        print("0. Exit")
        print("-" * 80)

    def select_function(self):
        """Interactive function selection."""
        print("\n" + "-" * 80)
        print("SELECT OPTIMIZATION FUNCTION")
        print("-" * 80)
        for idx, func_name in enumerate(self.functions, 1):
            print(f"{idx}. {func_name.capitalize()} Function")
        print("-" * 80)

        try:
            choice = int(input("\nEnter choice (1-5): "))
            if 1 <= choice <= len(self.functions):
                func_name = self.functions[choice - 1]
                self.current_function = get_function(func_name)
                print(f"\n✓ Selected: {self.current_function.name}")
                return True
            else:
                print("\n✗ Invalid choice!")
                return False
        except ValueError:
            print("\n✗ Invalid input!")
            return False

    def run_optimization(self):
        """Run gradient descent optimization with user parameters."""
        if self.current_function is None:
            print("\n✗ Please select a function first!")
            return

        print("\n" + "-" * 80)
        print("GRADIENT DESCENT CONFIGURATION")
        print("-" * 80)

        try:
            print("\nInitial Point:")
            x0 = float(input("  x0 (default: -2.0): ") or "-2.0")
            y0 = float(input("  y0 (default: 2.0): ") or "2.0")
            initial_point = np.array([x0, y0])

            print("\nOptimization Parameters:")
            lr = float(input("  Learning rate (default: 0.01): ") or "0.01")
            max_iter = int(input("  Max iterations (default: 500): ") or "500")
            tolerance = float(input("  Tolerance (default: 1e-6): ") or "1e-6")

            print("\nAdvanced Options:")
            momentum = float(input("  Momentum (0.0-0.99, default: 0.0): ") or "0.0")
            nesterov_input = input("  Use Nesterov momentum? (y/n, default: n): ") or "n"
            nesterov = nesterov_input.lower() == 'y'

            print("\n" + "-" * 80)
            print("Running optimization...")
            print("-" * 80)

            optimizer = GradientDescentOptimizer(
                learning_rate=lr,
                max_iterations=max_iter,
                tolerance=tolerance,
                momentum=momentum,
                nesterov=nesterov
            )

            self.current_result = optimizer.optimize(
                func=self.current_function,
                grad_func=self.current_function.gradient,
                x0=initial_point,
                verbose=True
            )

            print("\n" + "-" * 80)
            print("OPTIMIZATION RESULTS")
            print("-" * 80)
            print(f"Converged: {self.current_result.converged}")
            print(f"Iterations: {self.current_result.iterations}")
            print(f"Final point: ({self.current_result.final_point[0]:.6f}, "
                  f"{self.current_result.final_point[1]:.6f})")
            print(f"Final value: {self.current_result.final_value:.6f}")
            print(f"Final gradient norm: {self.current_result.gradients[-1]:.6e}")

            if self.current_function.optimal_point is not None:
                distance = np.linalg.norm(
                    self.current_result.final_point - self.current_function.optimal_point
                )
                print(f"Distance to optimum: {distance:.6e}")

            print("-" * 80)

        except ValueError as e:
            print(f"\n✗ Invalid input: {e}")
        except Exception as e:
            print(f"\n✗ Error during optimization: {e}")

    def visualize_results(self):
        """Interactive visualization menu."""
        if self.current_result is None:
            print("\n✗ No optimization results available! Run optimization first.")
            return

        print("\n" + "-" * 80)
        print("VISUALIZATION OPTIONS")
        print("-" * 80)
        print("1. Contour Plot with Trajectory")
        print("2. 3D Surface Plot")
        print("3. Gradient Vector Field")
        print("4. Convergence Analysis")
        print("5. All Visualizations")
        print("-" * 80)

        try:
            choice = int(input("\nEnter choice (1-5): "))

            x_range = (-5, 5)
            y_range = (-5, 5)

            if self.current_function.name == "Rosenbrock Function":
                x_range = (-2, 2)
                y_range = (-1, 3)
            elif self.current_function.name == "Himmelblau Function":
                x_range = (-5, 5)
                y_range = (-5, 5)
            elif self.current_function.name == "Saddle Function":
                x_range = (-3, 3)
                y_range = (-3, 3)

            if choice == 1 or choice == 5:
                self.visualizer.plot_contour_with_trajectory(
                    self.current_function,
                    self.current_result,
                    x_range=x_range,
                    y_range=y_range,
                    save_name=f"{self.current_function.name.lower().replace(' ', '_')}_contour.png"
                )

            if choice == 2 or choice == 5:
                self.visualizer.plot_3d_surface(
                    self.current_function,
                    self.current_result,
                    x_range=x_range,
                    y_range=y_range,
                    save_name=f"{self.current_function.name.lower().replace(' ', '_')}_3d.png"
                )

            if choice == 3 or choice == 5:
                self.visualizer.plot_gradient_field(
                    self.current_function,
                    self.current_result,
                    x_range=x_range,
                    y_range=y_range,
                    save_name=f"{self.current_function.name.lower().replace(' ', '_')}_gradient_field.png"
                )

            if choice == 4 or choice == 5:
                self.visualizer.plot_convergence(
                    self.current_result,
                    save_name=f"{self.current_function.name.lower().replace(' ', '_')}_convergence.png"
                )

        except ValueError:
            print("\n✗ Invalid choice!")

    def compare_learning_rates_interactive(self):
        """Interactive learning rate comparison."""
        if self.current_function is None:
            print("\n✗ Please select a function first!")
            return

        print("\n" + "-" * 80)
        print("LEARNING RATE COMPARISON")
        print("-" * 80)

        try:
            print("\nInitial Point:")
            x0 = float(input("  x0 (default: -2.0): ") or "-2.0")
            y0 = float(input("  y0 (default: 2.0): ") or "2.0")
            initial_point = np.array([x0, y0])

            print("\nLearning Rates (comma-separated):")
            print("  Example: 0.001, 0.01, 0.1")
            lr_input = input("  Enter learning rates: ") or "0.001, 0.01, 0.1"
            learning_rates = [float(lr.strip()) for lr in lr_input.split(',')]

            max_iter = int(input("\nMax iterations (default: 500): ") or "500")

            print("\n" + "-" * 80)
            print("Running comparisons...")
            print("-" * 80)

            results = compare_learning_rates(
                func=self.current_function,
                grad_func=self.current_function.gradient,
                x0=initial_point,
                learning_rates=learning_rates,
                max_iterations=max_iter
            )

            print("\nResults:")
            for lr, result in zip(learning_rates, results):
                print(f"\nLearning Rate: {lr:.4f}")
                print(f"  Converged: {result.converged}")
                print(f"  Iterations: {result.iterations}")
                print(f"  Final value: {result.final_value:.6f}")

            x_range = (-5, 5)
            y_range = (-5, 5)

            if self.current_function.name == "Rosenbrock Function":
                x_range = (-2, 2)
                y_range = (-1, 3)

            self.visualizer.compare_learning_rates_plot(
                self.current_function,
                results,
                learning_rates,
                x_range=x_range,
                y_range=y_range,
                save_name=f"{self.current_function.name.lower().replace(' ', '_')}_lr_comparison.png"
            )

        except ValueError as e:
            print(f"\n✗ Invalid input: {e}")

    def demonstrate_saddle_point(self):
        """Demonstrate saddle point behavior."""
        print("\n" + "-" * 80)
        print("SADDLE POINT DEMONSTRATION")
        print("-" * 80)

        func = get_function('saddle')

        initial_points = [
            np.array([2.0, 2.0]),
            np.array([-2.0, 2.0]),
            np.array([2.0, -2.0]),
            np.array([-2.0, -2.0]),
            np.array([0.1, 0.1])
        ]

        print("\nRunning optimization from multiple starting points...")

        results = []
        for idx, x0 in enumerate(initial_points, 1):
            print(f"\n  Starting point {idx}: ({x0[0]:.1f}, {x0[1]:.1f})")
            optimizer = GradientDescentOptimizer(
                learning_rate=0.1,
                max_iterations=100,
                tolerance=1e-6
            )
            result = optimizer.optimize(func, func.gradient, x0, verbose=False)
            results.append(result)
            print(f"    → Final: ({result.final_point[0]:.4f}, {result.final_point[1]:.4f})")

        self.visualizer.plot_saddle_point_demonstration(
            func,
            results,
            initial_points,
            save_name="saddle_point_demonstration.png"
        )

    def verify_gradient_implementation(self):
        """Verify gradient implementation using finite differences."""
        if self.current_function is None:
            print("\n✗ Please select a function first!")
            return

        print("\n" + "-" * 80)
        print("GRADIENT VERIFICATION")
        print("-" * 80)

        try:
            print("\nTest Point:")
            x = float(input("  x (default: 1.5): ") or "1.5")
            y = float(input("  y (default: 1.5): ") or "1.5")
            test_point = np.array([x, y])

            analytical, numerical, error = verify_gradient(
                self.current_function,
                test_point
            )

            print("\n" + "-" * 80)
            print("VERIFICATION RESULTS")
            print("-" * 80)
            print(f"Test point: ({test_point[0]:.4f}, {test_point[1]:.4f})")
            print(f"\nAnalytical gradient: [{analytical[0]:.8f}, {analytical[1]:.8f}]")
            print(f"Numerical gradient:  [{numerical[0]:.8f}, {numerical[1]:.8f}]")
            print(f"\nRelative error: {error:.6e}")

            if error < 1e-5:
                print("\n✓ Gradient implementation is CORRECT!")
            else:
                print("\n✗ Warning: Large gradient error detected!")

            print("-" * 80)

        except ValueError as e:
            print(f"\n✗ Invalid input: {e}")

    def show_function_info(self):
        """Display detailed function information."""
        if self.current_function is None:
            print("\n✗ Please select a function first!")
            return

        print("\n" + "=" * 80)
        print(f"FUNCTION INFORMATION: {self.current_function.name}")
        print("=" * 80)

        test_point = np.array([1.0, 1.0])
        value = self.current_function(test_point)
        gradient = self.current_function.gradient(test_point)
        hessian = self.current_function.hessian(test_point)

        print(f"\nOptimal Point: {self.current_function.optimal_point}")
        print(f"Optimal Value: {self.current_function.optimal_value}")

        print(f"\nFunction value at (1, 1): {value:.6f}")
        print(f"Gradient at (1, 1): [{gradient[0]:.6f}, {gradient[1]:.6f}]")
        print(f"\nHessian at (1, 1):")
        print(f"  [{hessian[0, 0]:8.4f}, {hessian[0, 1]:8.4f}]")
        print(f"  [{hessian[1, 0]:8.4f}, {hessian[1, 1]:8.4f}]")

        eigenvalues = np.linalg.eigvals(hessian)
        print(f"\nHessian eigenvalues: [{eigenvalues[0]:.4f}, {eigenvalues[1]:.4f}]")

        if np.all(eigenvalues > 0):
            print("  → Positive definite (local minimum)")
        elif np.all(eigenvalues < 0):
            print("  → Negative definite (local maximum)")
        else:
            print("  → Indefinite (saddle point)")

        print("=" * 80)

    def run(self):
        """Main application loop."""
        self.print_header()

        while True:
            self.print_menu()

            try:
                choice = input("\nEnter choice: ").strip()

                if choice == '0':
                    print("\n" + "=" * 80)
                    print("Thank you for using Advanced Gradient Descent Visualizer!")
                    print("Developed by Emrullah Erce Dutkan")
                    print("=" * 80 + "\n")
                    sys.exit(0)

                elif choice == '1':
                    self.select_function()

                elif choice == '2':
                    self.run_optimization()

                elif choice == '3':
                    self.visualize_results()

                elif choice == '4':
                    self.compare_learning_rates_interactive()

                elif choice == '5':
                    self.demonstrate_saddle_point()

                elif choice == '6':
                    self.verify_gradient_implementation()

                elif choice == '7':
                    self.show_function_info()

                else:
                    print("\n✗ Invalid choice! Please try again.")

            except KeyboardInterrupt:
                print("\n\n" + "=" * 80)
                print("Interrupted by user. Exiting...")
                print("=" * 80 + "\n")
                sys.exit(0)

            except Exception as e:
                print(f"\n✗ An error occurred: {e}")


def main():
    """Entry point for the application."""
    cli = InteractiveCLI()
    cli.run()


if __name__ == "__main__":
    main()
