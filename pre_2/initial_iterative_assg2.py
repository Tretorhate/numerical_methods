import numpy as np
import time
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Matplotlib import failed: {e}")
    print("Running without plotting capabilities...")
    MATPLOTLIB_AVAILABLE = False

from scipy.linalg import solve_banded

# Given Parameters
L = 1.0          # Rod length (m)
alpha = 0.01     # Thermal diffusivity (m²/s)
N = 50           # Number of spatial grid points
dx = L / (N - 1) # Spatial step
dt = 0.005       # Time step (s)

# Spatial grid
x = np.linspace(0, L, N)

# Courant number
r = alpha * dt / (dx**2)

print("┌─────────────────────────────────────────────────────────────┐")
print("│      TRANSIENT HEAT CONDUCTION - ITERATIVE METHODS          │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("PARAMETERS")
print(f"   L  = {L:.2f} m        a  = {alpha:.4f} m²/s")
print(f"   N  = {N}            dx = {dx:.4f} m")
print(f"   dt = {dt:.4f} s     r  = {r:.4f}")
print()

# Analytical Solution
def analytical_solution(x, t):
    """Analytical solution: T(x,t) = sin(πx) * exp(-aπ²t)"""
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)

# Iterative Methods Implementation

def jacobi_iteration(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    Jacobi iterative method for solving Ax = b
    A: coefficient matrix (tridiagonal)
    b: right-hand side vector
    x0: initial guess (optional)
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    x_new = np.zeros(n)
    iterations = 0
    
    for iter_count in range(max_iter):
        # Jacobi update: x_i^(k+1) = (b_i - sum(A_ij * x_j^(k)))/A_ii
        for i in range(n):
            sum_term = 0
            for j in range(n):
                if i != j:
                    sum_term += A[i, j] * x[j]
            x_new[i] = (b[i] - sum_term) / A[i, i]
        
        # Check convergence
        if np.linalg.norm(x_new - x) < tol:
            iterations = iter_count + 1
            break
        
        x = x_new.copy()
        iterations = iter_count + 1
    
    return x_new, iterations

def gauss_seidel_iteration(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    Gauss-Seidel iterative method for solving Ax = b
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    x_old = x.copy()
    iterations = 0
    
    for iter_count in range(max_iter):
        for i in range(n):
            sum_term = 0
            for j in range(n):
                if i != j:
                    sum_term += A[i, j] * x[j]
            x[i] = (b[i] - sum_term) / A[i, i]
        
        # Check convergence
        if np.linalg.norm(x - x_old) < tol:
            iterations = iter_count + 1
            break
        
        x_old = x.copy()
        iterations = iter_count + 1
    
    return x, iterations

def sor_iteration(A, b, omega=1.2, x0=None, max_iter=1000, tol=1e-6):
    """
    Successive Over-Relaxation (SOR) method for solving Ax = b
    omega: relaxation parameter (1 < omega < 2 for convergence)
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    x_old = x.copy()
    iterations = 0
    
    for iter_count in range(max_iter):
        for i in range(n):
            sum_term = 0
            for j in range(n):
                if i != j:
                    sum_term += A[i, j] * x[j]
            
            # SOR update: x_i = (1-omega)*x_i + omega*(b_i - sum)/A_ii
            x[i] = (1 - omega) * x[i] + omega * (b[i] - sum_term) / A[i, i]
        
        # Check convergence
        if np.linalg.norm(x - x_old) < tol:
            iterations = iter_count + 1
            break
        
        x_old = x.copy()
        iterations = iter_count + 1
    
    return x, iterations

def build_tridiagonal_matrix(N, r, scheme='implicit'):
    """
    Build tridiagonal matrix for heat equation
    scheme: 'implicit' or 'crank_nicolson'
    """
    A = np.zeros((N, N))
    
    if scheme == 'implicit':
        # Implicit: (1 + 2r)T_i^{n+1} - r(T_{i+1}^{n+1} + T_{i-1}^{n+1}) = T_i^n
        for i in range(N):
            A[i, i] = 1 + 2*r
            if i > 0:
                A[i, i-1] = -r
            if i < N-1:
                A[i, i+1] = -r
        
        # Boundary conditions
        A[0, 0] = 1
        A[0, 1] = 0
        A[N-1, N-1] = 1
        A[N-1, N-2] = 0
        
    elif scheme == 'crank_nicolson':
        # Crank-Nicolson: (1 + r)T_i^{n+1} - r/2(T_{i+1}^{n+1} + T_{i-1}^{n+1}) = ...
        for i in range(N):
            A[i, i] = 1 + r
            if i > 0:
                A[i, i-1] = -r/2
            if i < N-1:
                A[i, i+1] = -r/2
        
        # Boundary conditions
        A[0, 0] = 1
        A[0, 1] = 0
        A[N-1, N-1] = 1
        A[N-1, N-2] = 0
    
    return A

# Modified Numerical Schemes with Iterative Methods

def explicit_scheme_iterative(N, dx, dt, alpha, t_final):
    """Explicit scheme (unchanged - no linear system to solve)"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        T_new = T.copy()
        for i in range(1, N-1):
            T_new[i] = T[i] + r * (T[i+1] - 2*T[i] + T[i-1])
        T_new[0] = 0
        T_new[-1] = 0
        T = T_new
    
    return x, T

def implicit_scheme_iterative(N, dx, dt, alpha, t_final, method='jacobi', omega=1.2):
    """Implicit scheme using iterative methods"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    # Build coefficient matrix
    A = build_tridiagonal_matrix(N, r, 'implicit')
    
    total_iterations = 0
    
    for n in range(n_steps):
        b = T.copy()
        b[0] = 0
        b[-1] = 0
        
        # Solve Ax = b using iterative method
        if method == 'jacobi':
            T, iterations = jacobi_iteration(A, b, T, tol=1e-8)
        elif method == 'gauss_seidel':
            T, iterations = gauss_seidel_iteration(A, b, T, tol=1e-8)
        elif method == 'sor':
            T, iterations = sor_iteration(A, b, omega, T, tol=1e-8)
        
        total_iterations += iterations
    
    return x, T, total_iterations

def crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, method='jacobi', omega=1.2):
    """Crank-Nicolson scheme using iterative methods"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    # Build coefficient matrix
    A = build_tridiagonal_matrix(N, r, 'crank_nicolson')
    
    total_iterations = 0
    
    for n in range(n_steps):
        # Build right-hand side for Crank-Nicolson
        b = T.copy()
        for i in range(1, N-1):
            b[i] = T[i] + 0.5*r*(T[i+1] - 2*T[i] + T[i-1])
        
        b[0] = 0
        b[-1] = 0
        
        # Solve Ax = b using iterative method
        if method == 'jacobi':
            T, iterations = jacobi_iteration(A, b, T, tol=1e-8)
        elif method == 'gauss_seidel':
            T, iterations = gauss_seidel_iteration(A, b, T, tol=1e-8)
        elif method == 'sor':
            T, iterations = sor_iteration(A, b, omega, T, tol=1e-8)
        
        total_iterations += iterations
    
    return x, T, total_iterations

def dufort_frankel_scheme_iterative(N, dx, dt, alpha, t_final):
    """DuFort-Frankel scheme (unchanged - no linear system to solve)"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    
    T_old = np.sin(np.pi * x)
    
    # First step: Forward Euler
    T_current = T_old.copy()
    for i in range(1, N-1):
        T_current[i] = T_old[i] + r * (T_old[i+1] - 2*T_old[i] + T_old[i-1])
    T_current[0] = 0
    T_current[-1] = 0
    
    n_steps = int(t_final / dt)
    
    for n in range(1, n_steps):
        T_new = np.zeros(N)
        
        for i in range(1, N-1):
            numerator = (1 - 2*r) * T_old[i] + 2*r * (T_current[i+1] + T_current[i-1])
            T_new[i] = numerator / (1 + 2*r)
        
        T_new[0] = 0
        T_new[-1] = 0
        
        T_old = T_current.copy()
        T_current = T_new.copy()
    
    return x, T_current

# Analysis and Comparison

print("┌─────────────────────────────────────────────────────────────┐")
print("│  ITERATIVE METHODS COMPARISON                                 │")
print("└─────────────────────────────────────────────────────────────┘")
print()

# Test different iterative methods
t_final = 1.0
T_analytical = analytical_solution(x, t_final)

methods_to_test = {
    'Explicit': explicit_scheme_iterative,
    'Implicit-Jacobi': lambda N, dx, dt, alpha, t_final: implicit_scheme_iterative(N, dx, dt, alpha, t_final, 'jacobi'),
    'Implicit-Gauss-Seidel': lambda N, dx, dt, alpha, t_final: implicit_scheme_iterative(N, dx, dt, alpha, t_final, 'gauss_seidel'),
    'Implicit-SOR': lambda N, dx, dt, alpha, t_final: implicit_scheme_iterative(N, dx, dt, alpha, t_final, 'sor'),
    'Crank-Nicolson-Jacobi': lambda N, dx, dt, alpha, t_final: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, 'jacobi'),
    'Crank-Nicolson-Gauss-Seidel': lambda N, dx, dt, alpha, t_final: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, 'gauss_seidel'),
    'Crank-Nicolson-SOR': lambda N, dx, dt, alpha, t_final: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, 'sor'),
    'DuFort-Frankel': dufort_frankel_scheme_iterative
}

errors = {}
iterations_data = {}
timing_data = {}

print("Computing solutions and analyzing convergence...")
print()

for method_name, method_func in methods_to_test.items():
    print(f"Running {method_name}...")
    
    # Time the execution
    start_time = time.time()
    
    if 'Jacobi' in method_name or 'Gauss-Seidel' in method_name or 'SOR' in method_name:
        result = method_func(N, dx, dt, alpha, t_final)
        if len(result) == 3:  # Has iteration count
            x_num, T_num, total_iterations = result
            iterations_data[method_name] = total_iterations
        else:
            x_num, T_num = result
            iterations_data[method_name] = 0
    else:
        x_num, T_num = method_func(N, dx, dt, alpha, t_final)
        iterations_data[method_name] = 0
    
    end_time = time.time()
    execution_time = end_time - start_time
    timing_data[method_name] = execution_time
    
    L2_error = np.sqrt(np.sum((T_num - T_analytical)**2) * dx)
    errors[method_name] = L2_error

# Display Results
print("┌─────────────────────────────────────────────────────────────┐")
print("│  RESULTS SUMMARY                                            │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("   ┌─────────────────────────────┬──────────────┬─────────────┬─────────────┐")
print("   │ Method                      │ L2-Error     │ Iterations  │ Time (s)    │")
print("   |─────────────────────────────┼──────────────┼─────────────┼─────────────┤")

for method_name in methods_to_test.keys():
    error = errors[method_name]
    iterations = iterations_data[method_name]
    timing = timing_data[method_name]
    print(f"   │ {method_name:27s} │ {error:.6e} │ {iterations:11d} │ {timing:.6f} │")

print("   └─────────────────────────────┴──────────────┴─────────────┴─────────────┘")
print()

# Visualization
if MATPLOTLIB_AVAILABLE:
    plt.figure(figsize=(20, 12))

    # Plot 1: Comparison of all methods
    plt.subplot(2, 3, 1)
    T_analytical = analytical_solution(x, t_final)
    plt.plot(x, T_analytical, 'k-', linewidth=2.5, label='Analytical', zorder=5)

    colors = {
        'Explicit': 'red',
        'Implicit-Jacobi': 'blue',
        'Implicit-Gauss-Seidel': 'cyan',
        'Implicit-SOR': 'navy',
        'Crank-Nicolson-Jacobi': 'green',
        'Crank-Nicolson-Gauss-Seidel': 'lime',
        'Crank-Nicolson-SOR': 'darkgreen',
        'DuFort-Frankel': 'purple'
    }

    markers = {
        'Explicit': 'o',
        'Implicit-Jacobi': 's',
        'Implicit-Gauss-Seidel': 's',
        'Implicit-SOR': 's',
        'Crank-Nicolson-Jacobi': '^',
        'Crank-Nicolson-Gauss-Seidel': '^',
        'Crank-Nicolson-SOR': '^',
        'DuFort-Frankel': 'd'
    }

    for method_name, method_func in methods_to_test.items():
        if 'Jacobi' in method_name or 'Gauss-Seidel' in method_name or 'SOR' in method_name:
            result = method_func(N, dx, dt, alpha, t_final)
            if len(result) == 3:
                x_num, T_num, _ = result
            else:
                x_num, T_num = result
        else:
            x_num, T_num = method_func(N, dx, dt, alpha, t_final)
        
        plt.plot(x_num, T_num, markers[method_name], color=colors[method_name],
                 markersize=3, markevery=4, label=method_name, alpha=0.7)

    plt.xlabel('Position x (m)', fontsize=10)
    plt.ylabel('Temperature T(x,t)', fontsize=10)
    plt.title('All Methods Comparison at t = 1.0 s', fontsize=11, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 2: Error comparison
    plt.subplot(2, 3, 2)
    method_names = list(errors.keys())
    error_values = list(errors.values())
    colors_bar = [colors[name] for name in method_names]

    bars = plt.bar(range(len(method_names)), error_values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1)

    plt.ylabel('L2-Error (log scale)', fontsize=10)
    plt.title('L2-Error Comparison', fontsize=11, fontweight='bold')
    plt.yscale('log')
    plt.xticks(range(len(method_names)), method_names, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, error) in enumerate(zip(bars, error_values)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{error:.1e}',
                 ha='center', va='bottom', fontsize=8, rotation=90)

    # Plot 3: Iteration count comparison
    plt.subplot(2, 3, 3)
    iterative_methods = [name for name in method_names if 'Jacobi' in name or 'Gauss-Seidel' in name or 'SOR' in name]
    iterative_iterations = [iterations_data[name] for name in iterative_methods]
    iterative_colors = [colors[name] for name in iterative_methods]

    if iterative_methods:
        bars = plt.bar(range(len(iterative_methods)), iterative_iterations, color=iterative_colors, alpha=0.7, edgecolor='black', linewidth=1)
        
        plt.ylabel('Total Iterations', fontsize=10)
        plt.title('Iteration Count Comparison', fontsize=11, fontweight='bold')
        plt.xticks(range(len(iterative_methods)), iterative_methods, rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, (bar, iterations) in enumerate(zip(bars, iterative_iterations)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                     f'{iterations}',
                     ha='center', va='bottom', fontsize=8)

    # Plot 4: Timing comparison
    plt.subplot(2, 3, 4)
    timing_values = list(timing_data.values())
    timing_colors = [colors[name] for name in method_names]

    bars = plt.bar(range(len(method_names)), timing_values, color=timing_colors, alpha=0.7, edgecolor='black', linewidth=1)

    plt.ylabel('Execution Time (s)', fontsize=10)
    plt.title('Execution Time Comparison', fontsize=11, fontweight='bold')
    plt.yscale('log')
    plt.xticks(range(len(method_names)), method_names, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, timing) in enumerate(zip(bars, timing_values)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{timing:.3f}',
                 ha='center', va='bottom', fontsize=8, rotation=90)

    # Plot 5: Efficiency comparison (Error vs Time)
    plt.subplot(2, 3, 5)
    for i, method_name in enumerate(method_names):
        plt.scatter(timing_data[method_name], errors[method_name], 
                   color=colors[method_name], s=100, alpha=0.7, 
                   label=method_name, edgecolors='black', linewidth=1)

    plt.xlabel('Execution Time (s)', fontsize=10)
    plt.ylabel('L2-Error', fontsize=10)
    plt.title('Efficiency: Error vs Time', fontsize=11, fontweight='bold')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 6: Convergence analysis for SOR with different omega values
    plt.subplot(2, 3, 6)
    omega_values = np.linspace(1.0, 1.9, 10)
    sor_iterations = []

    for omega in omega_values:
        _, _, iterations = implicit_scheme_iterative(N, dx, dt, alpha, t_final, 'sor', omega)
        sor_iterations.append(iterations)

    plt.plot(omega_values, sor_iterations, 'ro-', linewidth=2, markersize=6)
    plt.xlabel('Relaxation Parameter ω', fontsize=10)
    plt.ylabel('Total Iterations', fontsize=10)
    plt.title('SOR Convergence vs ω', fontsize=11, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Find optimal omega
    optimal_idx = np.argmin(sor_iterations)
    optimal_omega = omega_values[optimal_idx]
    plt.axvline(x=optimal_omega, color='red', linestyle='--', alpha=0.7, label=f'Optimal ω = {optimal_omega:.2f}')
    plt.legend()

    plt.tight_layout()
    plt.show()
else:
    print("\n" + "="*60)
    print("PLOTTING SKIPPED - Matplotlib not available")
    print("="*60)
    print()
    print("To enable plotting, please fix the NumPy compatibility issue:")
    print("1. Downgrade NumPy: pip install 'numpy<2'")
    print("2. Or upgrade matplotlib: pip install --upgrade matplotlib")
    print("3. Or reinstall matplotlib: pip uninstall matplotlib && pip install matplotlib")
    print()
    
    # Still perform SOR analysis for optimal omega even without plotting
    print("SOR Convergence Analysis (without plots):")
    omega_values = np.linspace(1.0, 1.9, 10)
    sor_iterations = []
    
    for omega in omega_values:
        _, _, iterations = implicit_scheme_iterative(N, dx, dt, alpha, t_final, 'sor', omega)
        sor_iterations.append(iterations)
    
    optimal_idx = np.argmin(sor_iterations)
    optimal_omega = omega_values[optimal_idx]
    print(f"Optimal relaxation parameter ω = {optimal_omega:.2f}")
    print(f"Minimum iterations = {sor_iterations[optimal_idx]}")
    print()
    
    # Timing analysis without plots
    print("TIME EFFICIENCY ANALYSIS (without plots):")
    fastest_method = min(timing_data, key=timing_data.get)
    slowest_method = max(timing_data, key=timing_data.get)
    fastest_time = timing_data[fastest_method]
    slowest_time = timing_data[slowest_method]
    
    print(f"Fastest method: {fastest_method} ({fastest_time:.4f} s)")
    print(f"Slowest method: {slowest_method} ({slowest_time:.4f} s)")
    print(f"Speed ratio: {slowest_time/fastest_time:.1f}x difference")
    
    # Find most efficient method (best error/time ratio)
    method_names_list = list(methods_to_test.keys())
    efficiency_ratios = {name: errors[name]/timing_data[name] for name in method_names_list}
    most_efficient = min(efficiency_ratios, key=efficiency_ratios.get)
    print(f"Most efficient (error/time): {most_efficient}")
    print()

# Analysis Summary
print("┌─────────────────────────────────────────────────────────────┐")
print("│  ITERATIVE METHODS ANALYSIS                                   │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("KEY FINDINGS:")
print()
print("1. CONVERGENCE RATE:")
print("   • Gauss-Seidel typically converges faster than Jacobi")
print("   • SOR with optimal ω can be significantly faster")
print("   • Optimal ω for SOR is typically between 1.2-1.8")
print()

print("2. ACCURACY:")
print("   • All iterative methods achieve similar accuracy to direct methods")
print("   • Crank-Nicolson schemes maintain 2nd-order accuracy")
print("   • Convergence tolerance affects final accuracy")
print()

print("3. COMPUTATIONAL COST & TIME EFFICIENCY:")
print("   • Iterative methods require more operations per time step")
print("   • But may be more memory efficient for large systems")
print("   • Choice depends on problem size and convergence requirements")
print()

# Find fastest and slowest methods
fastest_method = min(timing_data, key=timing_data.get)
slowest_method = max(timing_data, key=timing_data.get)
fastest_time = timing_data[fastest_method]
slowest_time = timing_data[slowest_method]

print("   TIME EFFICIENCY ANALYSIS:")
print(f"   • Fastest method: {fastest_method} ({fastest_time:.4f} s)")
print(f"   • Slowest method: {slowest_method} ({slowest_time:.4f} s)")
print(f"   • Speed ratio: {slowest_time/fastest_time:.1f}x difference")

# Find most efficient method (best error/time ratio)
method_names_list = list(methods_to_test.keys())
efficiency_ratios = {name: errors[name]/timing_data[name] for name in method_names_list}
most_efficient = min(efficiency_ratios, key=efficiency_ratios.get)
print(f"   • Most efficient (error/time): {most_efficient}")
print()

print("4. STABILITY:")
print("   • All iterative methods inherit stability from underlying schemes")
print("   • Convergence is guaranteed for diagonally dominant matrices")
print("   • SOR requires 0 < ω < 2 for convergence")
print()

print("┌─────────────────────────────────────────────────────────────┐")
print("│  COMPUTATION COMPLETED SUCCESSFULLY                         │")
print("└─────────────────────────────────────────────────────────────┘")
