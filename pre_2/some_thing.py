import numpy as np
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Matplotlib import failed: {e}")
    print("Running without plotting capabilities...")
    MATPLOTLIB_AVAILABLE = False

def print_header():
    """Print the main header"""
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│      TRANSIENT HEAT CONDUCTION - ITERATIVE METHODS          │")
    print("└─────────────────────────────────────────────────────────────┘")
    print()

def print_parameters(L, alpha, N, dx, dt, r, bc_left_desc, bc_right_desc):
    """Print current parameters"""
    print("PARAMETERS")
    print(f"   L  = {L:.2f} m        α  = {alpha:.4f} m²/s")
    print(f"   N  = {N}            dx = {dx:.4f} m")
    print(f"   dt = {dt:.4f} s     r  = {r:.4f}")
    print(f"   Left BC:  {bc_left_desc}")
    print(f"   Right BC: {bc_right_desc}")
    print()

# =============================================================================
# BOUNDARY CONDITION SYSTEM
# =============================================================================

def constant_bc(value):
    """
    Create a constant boundary condition function.
    
    Parameters:
    -----------
    value : float
        Constant temperature value
    
    Returns:
    --------
    callable : function(t, x) -> float
        Boundary condition function
    """
    return lambda t, x: value

def sin_bc(amplitude=1.0, frequency=1.0):
    """
    Create a sinusoidal spatial boundary condition.
    
    Parameters:
    -----------
    amplitude : float
        Amplitude of sine wave
    frequency : float
        Frequency multiplier (frequency * π * x)
    
    Returns:
    --------
    callable : function(t, x) -> float
        Boundary condition function
    """
    return lambda t, x: amplitude * np.sin(frequency * np.pi * x)

def time_varying_bc(amplitude, omega):
    """
    Create a time-varying boundary condition.
    
    Parameters:
    -----------
    amplitude : float
        Amplitude
    omega : float
        Angular frequency
    
    Returns:
    --------
    callable : function(t, x) -> float
        Boundary condition function
    """
    return lambda t, x: amplitude * np.sin(omega * t)

def custom_bc(func):
    """
    Wrap a custom boundary condition function.
    
    Parameters:
    -----------
    func : callable
        Function with signature func(t, x) -> float
    
    Returns:
    --------
    callable : function(t, x) -> float
        Boundary condition function
    """
    return func

# Initial Condition Function
def initial_condition(x, L, bc_left, bc_right, t=0.0):
    """
    Initial condition compatible with arbitrary boundary conditions.
    
    Parameters:
    -----------
    x : ndarray
        Spatial grid points
    L : float
        Domain length
    bc_left : callable
        Left boundary condition function(t, x)
    bc_right : callable
        Right boundary condition function(t, x)
    t : float
        Time (default 0.0)
    
    Returns:
    --------
    ndarray
        Initial temperature distribution
    """
    # Get boundary values at t=0
    T_left_val = bc_left(t, 0)
    T_right_val = bc_right(t, L)
    
    # Linear interpolation between boundaries + sinusoidal perturbation
    linear_part = T_left_val + (T_right_val - T_left_val) * x / L
    perturbation = np.sin(np.pi * x) * (1 - x/L) * (x/L)
    return linear_part + perturbation

# Analytical Solution
def analytical_solution(x, t, L, alpha, bc_left, bc_right):
    """
    Analytical solution for heat equation with arbitrary boundary conditions.
    
    Note: This is approximate for time-varying boundaries. For constant boundaries,
    it gives the exact solution.
    
    Parameters:
    -----------
    x : ndarray
        Spatial grid points
    t : float
        Time
    L : float
        Domain length
    alpha : float
        Thermal diffusivity
    bc_left : callable
        Left boundary condition function(t, x)
    bc_right : callable
        Right boundary condition function(t, x)
    
    Returns:
    --------
    ndarray
        Temperature distribution at time t
    """
    # Get boundary values at time t
    T_left_val = bc_left(t, 0)
    T_right_val = bc_right(t, L)
    
    # Linear steady-state solution
    linear_part = T_left_val + (T_right_val - T_left_val) * x / L
    # Transient solution (homogeneous part)
    transient_part = np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t) * (1 - x/L) * (x/L)
    return linear_part + transient_part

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
        
        # Boundary conditions (Dirichlet: T(0)=T_left, T(L)=T_right)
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
        
        # Boundary conditions (Dirichlet: T(0)=T_left, T(L)=T_right)
        A[0, 0] = 1
        A[0, 1] = 0
        A[N-1, N-1] = 1
        A[N-1, N-2] = 0
    
    return A

# Modified Numerical Schemes with Iterative Methods

def explicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right):
    """Explicit scheme (unchanged - no linear system to solve)"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = initial_condition(x, L, bc_left, bc_right)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        t = n * dt
        T_new = T.copy()
        for i in range(1, N-1):
            T_new[i] = T[i] + r * (T[i+1] - 2*T[i] + T[i-1])
        T_new[0] = bc_left(t + dt, 0)
        T_new[-1] = bc_right(t + dt, L)
        T = T_new
    
    return x, T

def implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, method='jacobi', omega=1.2):
    """Implicit scheme using iterative methods"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = initial_condition(x, L, bc_left, bc_right)
    n_steps = int(t_final / dt)
    
    # Build coefficient matrix
    A = build_tridiagonal_matrix(N, r, 'implicit')
    
    total_iterations = 0
    
    for n in range(n_steps):
        t = n * dt
        b = T.copy()
        b[0] = bc_left(t + dt, 0)
        b[-1] = bc_right(t + dt, L)
        
        # Solve Ax = b using iterative method
        if method == 'jacobi':
            T, iterations = jacobi_iteration(A, b, T, tol=1e-8)
        elif method == 'gauss_seidel':
            T, iterations = gauss_seidel_iteration(A, b, T, tol=1e-8)
        elif method == 'sor':
            T, iterations = sor_iteration(A, b, omega, T, tol=1e-8)
        
        total_iterations += iterations
    
    return x, T, total_iterations

def crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, method='jacobi', omega=1.2):
    """Crank-Nicolson scheme using iterative methods"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = initial_condition(x, L, bc_left, bc_right)
    n_steps = int(t_final / dt)
    
    # Build coefficient matrix
    A = build_tridiagonal_matrix(N, r, 'crank_nicolson')
    
    total_iterations = 0
    
    for n in range(n_steps):
        t = n * dt
        # Build right-hand side for Crank-Nicolson
        b = T.copy()
        for i in range(1, N-1):
            b[i] = T[i] + 0.5*r*(T[i+1] - 2*T[i] + T[i-1])
        
        b[0] = bc_left(t + dt, 0)
        b[-1] = bc_right(t + dt, L)
        
        # Solve Ax = b using iterative method
        if method == 'jacobi':
            T, iterations = jacobi_iteration(A, b, T, tol=1e-8)
        elif method == 'gauss_seidel':
            T, iterations = gauss_seidel_iteration(A, b, T, tol=1e-8)
        elif method == 'sor':
            T, iterations = sor_iteration(A, b, omega, T, tol=1e-8)
        
        total_iterations += iterations
    
    return x, T, total_iterations

def dufort_frankel_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right):
    """DuFort-Frankel scheme (unchanged - no linear system to solve)"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    
    T_old = initial_condition(x, L, bc_left, bc_right)
    
    # First step: Forward Euler
    T_current = T_old.copy()
    for i in range(1, N-1):
        T_current[i] = T_old[i] + r * (T_old[i+1] - 2*T_old[i] + T_old[i-1])
    T_current[0] = bc_left(dt, 0)
    T_current[-1] = bc_right(dt, L)
    
    n_steps = int(t_final / dt)
    
    for n in range(1, n_steps):
        t = n * dt
        T_new = np.zeros(N)
        
        for i in range(1, N-1):
            numerator = (1 - 2*r) * T_old[i] + 2*r * (T_current[i+1] + T_current[i-1])
            T_new[i] = numerator / (1 + 2*r)
        
        T_new[0] = bc_left(t + dt, 0)
        T_new[-1] = bc_right(t + dt, L)
        
        T_old = T_current.copy()
        T_current = T_new.copy()
    
    return x, T_current


def create_visualization(methods_to_test, errors, iterations_data, t_final, x, L, alpha, bc_left, bc_right, N, dx, dt):
    """Create visualization plots"""
    if not MATPLOTLIB_AVAILABLE:
        return
    plt.figure(figsize=(15, 10))

    # Plot 1: Comparison of all methods
    plt.subplot(2, 2, 1)
    T_analytical = analytical_solution(x, t_final, L, alpha, bc_left, bc_right)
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
        result = method_func()
        if len(result) == 3:
            x_num, T_num, _ = result
        else:
            x_num, T_num = result
        
        plt.plot(x_num, T_num, markers[method_name], color=colors[method_name],
                 markersize=3, markevery=4, label=method_name, alpha=0.7)

    plt.xlabel('Position x (m)', fontsize=10)
    plt.ylabel('Temperature T(x,t)', fontsize=10)
    plt.title('All Methods Comparison at t = 1.0 s', fontsize=11, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 2: Error comparison
    plt.subplot(2, 2, 2)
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
    plt.subplot(2, 2, 3)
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

    # Plot 4: Convergence analysis for SOR with different omega values
    plt.subplot(2, 2, 4)
    omega_values = np.linspace(1.0, 1.9, 10)
    sor_iterations = []

    for omega in omega_values:
        _, _, iterations = implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'sor', omega)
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

def print_sor_analysis(t_final, N, dx, dt, alpha, L, bc_left, bc_right):
    """Print SOR analysis without plots"""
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
        _, _, iterations = implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'sor', omega)
        sor_iterations.append(iterations)
    
    optimal_idx = np.argmin(sor_iterations)
    optimal_omega = omega_values[optimal_idx]
    print(f"Optimal relaxation parameter ω = {optimal_omega:.2f}")
    print(f"Minimum iterations = {sor_iterations[optimal_idx]}")
    print()

# =============================================================================
# SIMULATION FUNCTION - UNIVERSAL BOUNDARY CONDITIONS
# =============================================================================

def run_simulation(L=1.0, alpha=0.01, t_final=1.0, N=50, dt=0.005, 
                  bc_left=None, bc_right=None, 
                  bc_left_desc="constant 0.0°C", bc_right_desc="constant 0.0°C"):
    """
    Run heat conduction simulation with universal boundary conditions.
    
    Parameters:
    -----------
    L : float
        Rod length (m)
    alpha : float
        Thermal diffusivity (m²/s)
    t_final : float
        Final time (s)
    N : int
        Number of spatial grid points
    dt : float
        Time step (s)
    bc_left : callable or None
        Left boundary condition function(t, x). If None, uses constant_bc(0.0)
    bc_right : callable or None
        Right boundary condition function(t, x). If None, uses constant_bc(0.0)
    bc_left_desc : str
        Description of left boundary condition for printing
    bc_right_desc : str
        Description of right boundary condition for printing
    
    Returns:
    --------
    errors : dict
        L2 errors for each method
    iterations_data : dict
        Iteration counts for iterative methods
    
    Examples:
    ---------
    # Example 1: Constant boundaries (default)
    run_simulation()
    
    # Example 2: Constant non-zero boundaries
    run_simulation(bc_left=constant_bc(10.0), bc_right=constant_bc(5.0),
                   bc_left_desc="constant 10.0°C", bc_right_desc="constant 5.0°C")
    
    # Example 3: Sinusoidal spatial boundary
    run_simulation(bc_left=sin_bc(amplitude=1.0, frequency=1.0), 
                   bc_left_desc="sin(πx)")
    
    # Example 4: Time-varying boundary
    run_simulation(bc_left=time_varying_bc(amplitude=10.0, omega=2*np.pi),
                   bc_left_desc="10·sin(2πt)")
    
    # Example 5: Custom boundary function
    custom_func = lambda t, x: 5.0 + 2.0*np.sin(np.pi*t) * np.cos(np.pi*x)
    run_simulation(bc_left=custom_bc(custom_func),
                   bc_left_desc="5 + 2·sin(πt)·cos(πx)")
    """
    
    # Set default boundary conditions if not provided
    if bc_left is None:
        bc_left = constant_bc(0.0)
    if bc_right is None:
        bc_right = constant_bc(0.0)
    
    # Calculate derived parameters
    x = np.linspace(0, L, N)
    dx = L / (N - 1)
    r = alpha * dt / (dx**2)
    
    print_header()
    print_parameters(L, alpha, N, dx, dt, r, bc_left_desc, bc_right_desc)
    
    # Test different iterative methods
    T_analytical = analytical_solution(x, t_final, L, alpha, bc_left, bc_right)
    
    # Create method wrappers with all parameters bound
    methods_to_test = {
        'Explicit': lambda: explicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right),
        'Implicit-Jacobi': lambda: implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'jacobi'),
        'Implicit-Gauss-Seidel': lambda: implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'gauss_seidel'),
        'Implicit-SOR': lambda: implicit_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'sor'),
        'Crank-Nicolson-Jacobi': lambda: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'jacobi'),
        'Crank-Nicolson-Gauss-Seidel': lambda: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'gauss_seidel'),
        'Crank-Nicolson-SOR': lambda: crank_nicolson_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right, 'sor'),
        'DuFort-Frankel': lambda: dufort_frankel_scheme_iterative(N, dx, dt, alpha, t_final, L, bc_left, bc_right)
    }

    errors = {}
    iterations_data = {}

    print("Computing solutions...")
    print()

    for method_name, method_func in methods_to_test.items():
        print(f"Running {method_name}...")
        
        result = method_func()
        if len(result) == 3:  # Has iteration count
            x_num, T_num, total_iterations = result
            iterations_data[method_name] = total_iterations
        else:
            x_num, T_num = result
            iterations_data[method_name] = 0
        
        L2_error = np.sqrt(np.sum((T_num - T_analytical)**2) * dx)
        errors[method_name] = L2_error

    # Display Results
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  RESULTS SUMMARY                                            │")
    print("└─────────────────────────────────────────────────────────────┘")
    print()

    print("   ┌─────────────────────────────────┬──────────────┬─────────────┐")
    print("   │ Method                          │ L2-Error     │ Iterations  │")
    print("   |─────────────────────────────────┼──────────────┼─────────────┤")

    for method_name in methods_to_test.keys():
        error = errors[method_name]
        iterations = iterations_data[method_name]
        print(f"   │ {method_name:31s} │ {error:.6e} │ {iterations:11d} │")

    print("   └─────────────────────────────────┴──────────────┴─────────────┘")
    print()
    
    # Visualization
    if MATPLOTLIB_AVAILABLE:
        create_visualization(methods_to_test, errors, iterations_data, t_final, x, L, alpha, bc_left, bc_right, N, dx, dt)
    else:
        print_sor_analysis(t_final, N, dx, dt, alpha, L, bc_left, bc_right)
    
    return errors, iterations_data

# =============================================================================
# MAIN EXECUTION SECTION - UNIVERSAL BOUNDARY CONDITIONS
# =============================================================================

def main():
    """
    Main function - demonstrates universal boundary condition system
    
                        
                        
     ,---,    ,---,     
  ,`--.' |  .'  .' `\   
 /    /  :,---.'     \  
:    |.' '|   |  .`\  | 
`----':  |:   : |  '  | 
   '   ' ;|   ' '  ;  : 
   |   | |'   | ;  .  | 
   '   : ;|   | :  |  ' 
   |   | ''   : | /  ;  
   '   : ||   | '` ,/   
   ;   |.';   :  .'     
   '---'  |   ,.'       
          '---'         
                        
    """
    
    # ========================================================================
    # PHYSICAL PARAMETERS
    # ========================================================================
    L = 1.0              # Rod length (m)
    alpha = 0.01         # Thermal diffusivity (m²/s)
    t_final = 1.0        # Final time (s)
    N = 50               # Number of spatial grid points
    dt = 0.005           # Time step (s)
    
    # ========================================================================
    # BOUNDARY CONDITIONS - CHOOSE YOUR SCENARIO
    # ========================================================================
    
    # DEFAULT: Both boundaries at 0°C (constant)
    # bc_left = constant_bc(0.0)
    # bc_right = constant_bc(0.0)
    # bc_left_desc = "constant 0.0°C"
    # bc_right_desc = "constant 0.0°C"
    
    # ========================================================================
    
    # EXAMPLE 1: Constant non-zero boundaries
    bc_left = constant_bc(10.0)
    bc_right = constant_bc(5.0)
    bc_left_desc = "constant 10.0°C"
    bc_right_desc = "constant 5.0°C"
    
    # EXAMPLE 2: Sinusoidal spatial boundary (left)
    # bc_left = sin_bc(amplitude=1.0, frequency=1.0)
    # bc_left_desc = "sin(πx)"
    
    # EXAMPLE 3: Different sinusoidal boundary
    # bc_left = sin_bc(amplitude=5.0, frequency=2.0)
    # bc_left_desc = "5·sin(2πx)"
    
    # EXAMPLE 4: Time-varying boundary (left)
    # bc_left = time_varying_bc(amplitude=10.0, omega=2*np.pi)
    # bc_left_desc = "10·sin(2πt)"
    
    # EXAMPLE 5: Time-varying boundary (right)
    # bc_right = time_varying_bc(amplitude=5.0, omega=np.pi)
    # bc_right_desc = "5·sin(πt)"
    
    # EXAMPLE 6: Both boundaries time-varying
    # bc_left = time_varying_bc(amplitude=10.0, omega=2*np.pi)
    # bc_right = time_varying_bc(amplitude=5.0, omega=np.pi)
    # bc_left_desc = "10·sin(2πt)"
    # bc_right_desc = "5·sin(πt)"
    
    # EXAMPLE 7: Custom boundary function (complex)
    # bc_left = custom_bc(lambda t, x: 5.0 + 2.0*np.sin(np.pi*t) * np.cos(np.pi*x))
    # bc_left_desc = "5 + 2·sin(πt)·cos(πx)"
    
    # EXAMPLE 8: Exponential decay boundary
    # bc_left = custom_bc(lambda t, x: 10.0 * np.exp(-t))
    # bc_left_desc = "10·exp(-t)"
    
    # EXAMPLE 9: Piecewise boundary (heating then cooling)
    # bc_left = custom_bc(lambda t, x: 10.0 if t < 0.5 else 0.0)
    # bc_left_desc = "10°C (t<0.5), 0°C (t≥0.5)"
    
    # EXAMPLE 10: Polynomial boundary
    # bc_left = custom_bc(lambda t, x: 5.0 * (1 - t**2))
    # bc_left_desc = "5·(1-t²)"
    
    # ========================================================================
    # ADDITIONAL PARAMETER VARIATIONS
    # ========================================================================
    
    # Higher resolution
    # N = 100
    # dt = 0.001
    
    # Different rod properties
    # L = 2.0
    # alpha = 0.02
    
    # Longer simulation
    # t_final = 5.0
    
    # ========================================================================
    # RUN SIMULATION
    # ========================================================================
    errors, iterations = run_simulation(
        L=L,
        alpha=alpha,
        t_final=t_final,
        N=N,
        dt=dt,
        bc_left=bc_left,
        bc_right=bc_right,
        bc_left_desc=bc_left_desc,
        bc_right_desc=bc_right_desc
    )
    
    return errors, iterations


if __name__ == "__main__":
    main()
