# Quick Start Guide

**Advanced Gradient Descent Visualizer**
**Developed by Emrullah Erce Dutkan**

---

## Installation (2 minutes)

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/advanced-gradient-descent-visualizer.git
cd advanced-gradient-descent-visualizer
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "from src import GradientDescentOptimizer; print('✓ Ready!')"
```

---

## Running Examples

### Option 1: Interactive CLI (Recommended for Beginners)

```bash
python main.py
```

Follow the menu prompts:
1. Select function (try "1" for Quadratic)
2. Run gradient descent (option "2")
3. Use defaults by pressing Enter
4. Visualize results (option "3")

### Option 2: Jupyter Notebook (Recommended for Learning)

```bash
jupyter notebook demo.ipynb
```

Run all cells to see:
- Complete demonstrations
- Mathematical explanations
- Visualization gallery
- Comparative analyses

### Option 3: Python Script (Recommended for Developers)

Create `test.py`:

```python
import numpy as np
from src import RosenbrockFunction, GradientDescentOptimizer, GradientDescentVisualizer

# Setup
func = RosenbrockFunction()
optimizer = GradientDescentOptimizer(learning_rate=0.001, max_iterations=5000)
visualizer = GradientDescentVisualizer()

# Optimize
result = optimizer.optimize(
    func=func,
    grad_func=func.gradient,
    x0=np.array([-1.0, 1.0]),
    verbose=True
)

# Visualize
visualizer.plot_contour_with_trajectory(func, result, x_range=(-2, 2), y_range=(-1, 3))
visualizer.plot_3d_surface(func, result, x_range=(-2, 2), y_range=(-1, 3))
visualizer.plot_convergence(result)
```

Run:
```bash
python test.py
```

---

## 30-Second Test

Quick verification that everything works:

```bash
python -c "
import numpy as np
from src import QuadraticFunction, GradientDescentOptimizer

func = QuadraticFunction()
opt = GradientDescentOptimizer(learning_rate=0.1, max_iterations=100)
result = opt.optimize(func, func.gradient, np.array([3.0, 3.0]))

print(f'Converged: {result.converged}')
print(f'Final point: {result.final_point}')
print(f'Final value: {result.final_value:.8f}')
print('✓ All tests passed!')
"
```

Expected output:
```
Converged: True
Final point: [0. 0.]
Final value: 0.00000000
✓ All tests passed!
```

---

## Common Use Cases

### Compare Learning Rates

```python
from src import compare_learning_rates, GradientDescentVisualizer
import numpy as np

learning_rates = [0.001, 0.01, 0.1]
results = compare_learning_rates(
    func=func,
    grad_func=func.gradient,
    x0=np.array([2.0, 2.0]),
    learning_rates=learning_rates
)

visualizer = GradientDescentVisualizer()
visualizer.compare_learning_rates_plot(func, results, learning_rates)
```

### Use Momentum

```python
optimizer = GradientDescentOptimizer(
    learning_rate=0.001,
    max_iterations=3000,
    momentum=0.9,          # Add momentum
    nesterov=True          # Use Nesterov variant
)
```

### Verify Gradients

```python
from src import verify_gradient

analytical, numerical, error = verify_gradient(func, np.array([1.5, 1.5]))
print(f"Error: {error:.2e}")  # Should be < 1e-5
```

---

## Troubleshooting

### Import Error

**Problem**: `ModuleNotFoundError: No module named 'src'`

**Solution**: Make sure you're in the project directory and installed requirements:
```bash
cd advanced-gradient-descent-visualizer
pip install -r requirements.txt
```

### Matplotlib Display Issues

**Problem**: Plots don't show up

**Solution**:
- For CLI/scripts: Plots should appear in separate windows
- For Jupyter: Use `%matplotlib inline` at the top
- Check plots are saved in `./plots/` directory

### Slow Convergence

**Problem**: Optimization takes too long

**Solution**:
```python
# Increase learning rate
optimizer = GradientDescentOptimizer(learning_rate=0.01)  # Try 0.1, 0.5

# Add momentum
optimizer = GradientDescentOptimizer(learning_rate=0.01, momentum=0.9)

# Reduce max iterations for testing
optimizer = GradientDescentOptimizer(max_iterations=500)
```

### Divergence

**Problem**: Optimization diverges (NaN/Inf values)

**Solution**:
```python
# Decrease learning rate
optimizer = GradientDescentOptimizer(learning_rate=0.001)  # Try 0.0001

# Use adaptive learning rate
from src import AdaptiveGradientDescent
optimizer = AdaptiveGradientDescent()
```

---

## Next Steps

1. **Explore Functions**: Try all 5 test functions
2. **Read README.md**: Understand the mathematics
3. **Run Jupyter Notebook**: See complete examples
4. **Experiment**: Modify parameters and observe effects
5. **Implement Custom Functions**: Add your own test cases

---

## Getting Help

- **Documentation**: See [README.md](README.md)
- **Examples**: See [demo.ipynb](demo.ipynb)
- **Issues**: Report bugs on GitHub
- **Contact**: your.email@example.com

---

**Developed by Emrullah Erce Dutkan**
