# Developed by Emrullah Erce Dutkan

"""
Project Verification Script
============================
Verifies that the Advanced Gradient Descent Visualizer is correctly installed
and all core functionality works without requiring external dependencies.
"""

import sys
import os

def verify_structure():
    """Verify project directory structure."""
    print("=" * 70)
    print("VERIFYING PROJECT STRUCTURE")
    print("=" * 70)

    required_files = [
        'src/__init__.py',
        'src/functions.py',
        'src/optimizers.py',
        'src/visualizer.py',
        'main.py',
        'demo.ipynb',
        'README.md',
        'requirements.txt',
        'LICENSE'
    ]

    all_exist = True
    for file in required_files:
        exists = os.path.exists(file)
        status = "✓" if exists else "✗"
        print(f"{status} {file}")
        all_exist = all_exist and exists

    return all_exist

def verify_imports():
    """Verify core imports work."""
    print("\n" + "=" * 70)
    print("VERIFYING CORE IMPORTS")
    print("=" * 70)

    try:
        from src.functions import (
            OptimizationFunction, QuadraticFunction, RosenbrockFunction,
            HimmelblauFunction, BealeFunction, SaddleFunction
        )
        print("✓ All function classes imported")

        from src.optimizers import (
            GradientDescentOptimizer, AdaptiveGradientDescent,
            OptimizationResult
        )
        print("✓ All optimizer classes imported")

        # Try importing visualizer (requires matplotlib)
        try:
            from src.visualizer import GradientDescentVisualizer
            print("✓ Visualizer imported (matplotlib available)")
        except ImportError:
            print("⚠ Visualizer not imported (matplotlib not installed)")
            print("  Note: Install matplotlib for visualization features")

        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def verify_functionality():
    """Verify basic optimization works."""
    print("\n" + "=" * 70)
    print("VERIFYING BASIC FUNCTIONALITY")
    print("=" * 70)

    try:
        import numpy as np
        from src.functions import QuadraticFunction, verify_gradient
        from src.optimizers import GradientDescentOptimizer

        # Test 1: Function evaluation
        func = QuadraticFunction()
        test_point = np.array([1.0, 1.0])
        value = func(test_point)
        print(f"✓ Function evaluation: f({test_point}) = {value}")

        # Test 2: Gradient evaluation
        grad = func.gradient(test_point)
        print(f"✓ Gradient evaluation: ∇f({test_point}) = {grad}")

        # Test 3: Hessian evaluation
        hess = func.hessian(test_point)
        print(f"✓ Hessian evaluation: shape = {hess.shape}")

        # Test 4: Gradient verification
        analytical, numerical, error = verify_gradient(func, test_point)
        print(f"✓ Gradient verification: error = {error:.2e}")

        if error > 1e-5:
            print(f"  ⚠ Warning: Gradient error is large!")
            return False

        # Test 5: Optimization
        optimizer = GradientDescentOptimizer(
            learning_rate=0.1,
            max_iterations=100,
            tolerance=1e-6
        )

        initial_point = np.array([3.0, 3.0])
        result = optimizer.optimize(
            func=func,
            grad_func=func.gradient,
            x0=initial_point,
            verbose=False
        )

        print(f"✓ Optimization completed:")
        print(f"  - Converged: {result.converged}")
        print(f"  - Iterations: {result.iterations}")
        print(f"  - Final point: {result.final_point}")
        print(f"  - Final value: {result.final_value:.8f}")

        if not result.converged:
            print(f"  ⚠ Warning: Optimization did not converge!")
            return False

        if result.final_value > 1e-6:
            print(f"  ⚠ Warning: Final value not close to minimum!")
            return False

        # Test 6: All functions instantiate
        from src.functions import RosenbrockFunction, HimmelblauFunction, BealeFunction, SaddleFunction

        functions = [
            QuadraticFunction(),
            RosenbrockFunction(),
            HimmelblauFunction(),
            BealeFunction(),
            SaddleFunction()
        ]

        print(f"✓ All {len(functions)} optimization functions instantiated")

        # Test 7: All functions evaluate correctly
        for f in functions:
            val = f(test_point)
            grad = f.gradient(test_point)
            hess = f.hessian(test_point)
            assert np.isfinite(val), f"{f.name} produced non-finite value"
            assert np.all(np.isfinite(grad)), f"{f.name} produced non-finite gradient"
            assert np.all(np.isfinite(hess)), f"{f.name} produced non-finite Hessian"

        print(f"✓ All functions evaluate correctly at test point")

        return True

    except Exception as e:
        print(f"✗ Functionality error: {e}")
        import traceback
        traceback.print_exc()
        return False

def verify_documentation():
    """Verify documentation exists and is non-empty."""
    print("\n" + "=" * 70)
    print("VERIFYING DOCUMENTATION")
    print("=" * 70)

    docs = {
        'README.md': 500,
        'QUICKSTART.md': 100,
        'SETUP_INSTRUCTIONS.md': 100
    }

    all_good = True
    for doc, min_lines in docs.items():
        if os.path.exists(doc):
            with open(doc, 'r') as f:
                lines = len(f.readlines())
            status = "✓" if lines >= min_lines else "⚠"
            print(f"{status} {doc}: {lines} lines (min: {min_lines})")
            all_good = all_good and (lines >= min_lines)
        else:
            print(f"✗ {doc}: Not found")
            all_good = False

    return all_good

def main():
    """Run all verification tests."""
    print("\n")
    print("=" * 70)
    print(" " * 10 + "ADVANCED GRADIENT DESCENT VISUALIZER")
    print(" " * 15 + "PROJECT VERIFICATION SCRIPT")
    print(" " * 15 + "Developed by Emrullah Erce Dutkan")
    print("=" * 70)
    print("\n")

    results = {}

    results['structure'] = verify_structure()
    results['imports'] = verify_imports()
    results['functionality'] = verify_functionality()
    results['documentation'] = verify_documentation()

    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    for test, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{status}: {test.upper()}")

    all_passed = all(results.values())

    print("\n" + "=" * 70)
    if all_passed:
        print("✓✓✓ ALL VERIFICATIONS PASSED ✓✓✓")
        print("=" * 70)
        print("\nProject is ready for use!")
        print("\nNext steps:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Run interactive CLI: python main.py")
        print("  3. Try Jupyter notebook: jupyter notebook demo.ipynb")
        print("  4. Read documentation: README.md")
        print("\n" + "=" * 70)
        return 0
    else:
        print("✗✗✗ SOME VERIFICATIONS FAILED ✗✗✗")
        print("=" * 70)
        print("\nPlease check the errors above and fix them.")
        print("\n" + "=" * 70)
        return 1

if __name__ == "__main__":
    sys.exit(main())
