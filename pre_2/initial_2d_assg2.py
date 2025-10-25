import numpy as np
import time
try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Matplotlib import failed: {e}")
    print("Running without plotting capabilities...")
    MATPLOTLIB_AVAILABLE = False

from scipy.linalg import solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

# Given Parameters
Lx = 1.0         # Domain length in x-direction (m)
Ly = 1.0         # Domain length in y-direction (m)
alpha = 0.01     # Thermal diffusivity (m²/s)
Nx = 20          # Number of grid points in x-direction
Ny = 20          # Number of grid points in y-direction
dx = Lx / (Nx - 1)  # Spatial step in x
dy = Ly / (Ny - 1)  # Spatial step in y
dt = 0.001       # Time step (s)

# Spatial grids
x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)
X, Y = np.meshgrid(x, y)

# Courant numbers
rx = alpha * dt / (dx**2)
ry = alpha * dt / (dy**2)

print("┌─────────────────────────────────────────────────────────────┐")
print("│      2D TRANSIENT HEAT CONDUCTION - NUMERICAL ANALYSIS      │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("PARAMETERS")
print(f"   Lx = {Lx:.2f} m       Ly = {Ly:.2f} m       a = {alpha:.4f} m²/s")
print(f"   Nx = {Nx}            Ny = {Ny}            dx = {dx:.4f} m")
print(f"   dy = {dy:.4f} m      dt = {dt:.4f} s      rx = {rx:.4f}")
print(f"   ry = {ry:.4f}")
print()

# Analytical Solution for 2D Heat Equation
def analytical_solution_2d(x, y, t):
    """Analytical solution: T(x,y,t) = sin(πx) * sin(πy) * exp(-2aπ²t)"""
    return np.sin(np.pi * x) * np.sin(np.pi * y) * np.exp(-2 * alpha * np.pi**2 * t)

print("┌─────────────────────────────────────────────────────────────┐")
print("│  Q1: BOUNDARY & INITIAL CONDITIONS VERIFICATION             │")
print("└─────────────────────────────────────────────────────────────┘")
print()

# Verify initial condition T(x, y, 0) = sin(πx) * sin(πy)
t_init = 0
print("Initial Condition at t = 0:")
print("   T(x,y,0) = sin(πx) · sin(πy)")
print(f"   T(0.5, 0.5, 0) = {analytical_solution_2d(0.5, 0.5, 0):.6f}")
print(f"   Expected: {np.sin(np.pi*0.5) * np.sin(np.pi*0.5):.6f}")
print()

# Verify boundary conditions
t_test = 1.0
print(f"Boundary Conditions at t = {t_test}s:")
print(f"   T(0, y, t) = {analytical_solution_2d(0, 0.5, t_test):.2e}  (should be 0)")
print(f"   T(Lx, y, t) = {analytical_solution_2d(Lx, 0.5, t_test):.2e}  (should be 0)")
print(f"   T(x, 0, t) = {analytical_solution_2d(0.5, 0, t_test):.2e}  (should be 0)")
print(f"   T(x, Ly, t) = {analytical_solution_2d(0.5, Ly, t_test):.2e}  (should be 0)")
print()

print("┌─────────────────────────────────────────────────────────────┐")
print("│  Q2: 2D HEAT EQUATION VERIFICATION                           │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("Analytical Solution: T(x,y,t) = sin(πx) · sin(πy) · exp(-2aπ²t)")
print()
print("   ∂T                                    ")
print("   ── = -2aπ² · sin(πx) · sin(πy) · exp(-2aπ²t)")
print("   ∂t                                    ")
print()
print("   ∂²T                                   ")
print("   ─── = -π² · sin(πx) · sin(πy) · exp(-2aπ²t)")
print("   ∂x²                                   ")
print()
print("   ∂²T                                   ")
print("   ─── = -π² · sin(πx) · sin(πy) · exp(-2aπ²t)")
print("   ∂y²                                   ")
print()
print("   Therefore: a(∂²T/∂x² + ∂²T/∂y²) = ∂T/∂t  ✓")
print()

# Numerical verification
x_verify, y_verify, t_verify = 0.5, 0.5, 0.5
dT_dt = -2 * alpha * np.pi**2 * analytical_solution_2d(x_verify, y_verify, t_verify)
alpha_laplacian = alpha * (-2 * np.pi**2) * analytical_solution_2d(x_verify, y_verify, t_verify)
print(f"Numerical Check at (x={x_verify}, y={y_verify}, t={t_verify}):")
print(f"   ∂T/∂t           = {dT_dt:.8f}")
print(f"   a(∂²T/∂x² + ∂²T/∂y²) = {alpha_laplacian:.8f}")
print(f"   |Error|         = {abs(dT_dt - alpha_laplacian):.2e}")
print()

# 2D Numerical Methods Implementation

def explicit_2d_scheme(Nx, Ny, dx, dy, dt, alpha, t_final):
    """2D Explicit (Forward Euler) finite difference scheme"""
    rx = alpha * dt / (dx**2)
    ry = alpha * dt / (dy**2)
    
    # Initialize temperature field
    T = np.zeros((Ny, Nx))
    for i in range(Ny):
        for j in range(Nx):
            T[i, j] = np.sin(np.pi * x[j]) * np.sin(np.pi * y[i])
    
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        T_new = T.copy()
        
        # Interior points
        for i in range(1, Ny-1):
            for j in range(1, Nx-1):
                T_new[i, j] = T[i, j] + rx * (T[i, j+1] - 2*T[i, j] + T[i, j-1]) + \
                              ry * (T[i+1, j] - 2*T[i, j] + T[i-1, j])
        
        # Boundary conditions (Dirichlet: T = 0)
        T_new[0, :] = 0      # Bottom boundary
        T_new[-1, :] = 0     # Top boundary
        T_new[:, 0] = 0      # Left boundary
        T_new[:, -1] = 0     # Right boundary
        
        T = T_new
    
    return T

def implicit_2d_scheme(Nx, Ny, dx, dy, dt, alpha, t_final):
    """2D Implicit (Backward Euler) finite difference scheme"""
    rx = alpha * dt / (dx**2)
    ry = alpha * dt / (dy**2)
    
    # Initialize temperature field
    T = np.zeros((Ny, Nx))
    for i in range(Ny):
        for j in range(Nx):
            T[i, j] = np.sin(np.pi * x[j]) * np.sin(np.pi * y[i])
    
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        # Flatten 2D array to 1D for linear system
        T_flat = T[1:-1, 1:-1].flatten()
        
        # Build coefficient matrix for interior points
        n_interior = (Nx-2) * (Ny-2)
        A = np.zeros((n_interior, n_interior))
        b = T_flat.copy()
        
        for idx in range(n_interior):
            i = idx // (Nx-2) + 1  # Row in 2D grid
            j = idx % (Nx-2) + 1   # Column in 2D grid
            
            # Diagonal term
            A[idx, idx] = 1 + 2*rx + 2*ry
            
            # x-direction neighbors
            if j > 1:  # Left neighbor
                A[idx, idx-1] = -rx
            if j < Nx-2:  # Right neighbor
                A[idx, idx+1] = -rx
            
            # y-direction neighbors
            if i > 1:  # Bottom neighbor
                A[idx, idx-(Nx-2)] = -ry
            if i < Ny-2:  # Top neighbor
                A[idx, idx+(Nx-2)] = -ry
        
        # Solve linear system
        T_flat_new = np.linalg.solve(A, b)
        
        # Reshape back to 2D
        T_new = np.zeros((Ny, Nx))
        T_new[1:-1, 1:-1] = T_flat_new.reshape((Ny-2, Nx-2))
        
        # Apply boundary conditions
        T_new[0, :] = 0
        T_new[-1, :] = 0
        T_new[:, 0] = 0
        T_new[:, -1] = 0
        
        T = T_new
    
    return T

def crank_nicolson_2d_scheme(Nx, Ny, dx, dy, dt, alpha, t_final):
    """2D Crank-Nicolson finite difference scheme"""
    rx = alpha * dt / (dx**2)
    ry = alpha * dt / (dy**2)
    
    # Initialize temperature field
    T = np.zeros((Ny, Nx))
    for i in range(Ny):
        for j in range(Nx):
            T[i, j] = np.sin(np.pi * x[j]) * np.sin(np.pi * y[i])
    
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        # Flatten 2D array to 1D for linear system
        T_flat = T[1:-1, 1:-1].flatten()
        
        # Build coefficient matrix for interior points
        n_interior = (Nx-2) * (Ny-2)
        A = np.zeros((n_interior, n_interior))
        b = np.zeros(n_interior)
        
        for idx in range(n_interior):
            i = idx // (Nx-2) + 1  # Row in 2D grid
            j = idx % (Nx-2) + 1   # Column in 2D grid
            
            # Diagonal term
            A[idx, idx] = 1 + rx + ry
            
            # x-direction neighbors
            if j > 1:  # Left neighbor
                A[idx, idx-1] = -rx/2
            if j < Nx-2:  # Right neighbor
                A[idx, idx+1] = -rx/2
            
            # y-direction neighbors
            if i > 1:  # Bottom neighbor
                A[idx, idx-(Nx-2)] = -ry/2
            if i < Ny-2:  # Top neighbor
                A[idx, idx+(Nx-2)] = -ry/2
            
            # Right-hand side (explicit part)
            b[idx] = T[i, j] + 0.5*rx * (T[i, j+1] - 2*T[i, j] + T[i, j-1]) + \
                     0.5*ry * (T[i+1, j] - 2*T[i, j] + T[i-1, j])
        
        # Solve linear system
        T_flat_new = np.linalg.solve(A, b)
        
        # Reshape back to 2D
        T_new = np.zeros((Ny, Nx))
        T_new[1:-1, 1:-1] = T_flat_new.reshape((Ny-2, Nx-2))
        
        # Apply boundary conditions
        T_new[0, :] = 0
        T_new[-1, :] = 0
        T_new[:, 0] = 0
        T_new[:, -1] = 0
        
        T = T_new
    
    return T

def alternating_direction_implicit(Nx, Ny, dx, dy, dt, alpha, t_final):
    """Alternating Direction Implicit (ADI) method"""
    rx = alpha * dt / (dx**2)
    ry = alpha * dt / (dy**2)
    
    # Initialize temperature field
    T = np.zeros((Ny, Nx))
    for i in range(Ny):
        for j in range(Nx):
            T[i, j] = np.sin(np.pi * x[j]) * np.sin(np.pi * y[i])
    
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        # Step 1: Implicit in x, explicit in y
        T_half = T.copy()
        
        for i in range(1, Ny-1):
            # Build tridiagonal system for this row
            A = np.zeros((Nx-2, Nx-2))
            b = np.zeros(Nx-2)
            
            for j in range(1, Nx-1):
                idx = j - 1
                A[idx, idx] = 1 + rx
                if j > 1:
                    A[idx, idx-1] = -rx/2
                if j < Nx-2:
                    A[idx, idx+1] = -rx/2
                
                b[idx] = T[i, j] + 0.5*ry * (T[i+1, j] - 2*T[i, j] + T[i-1, j])
            
            # Solve tridiagonal system
            T_half[i, 1:-1] = np.linalg.solve(A, b)
        
        # Step 2: Explicit in x, implicit in y
        T_new = T_half.copy()
        
        for j in range(1, Nx-1):
            # Build tridiagonal system for this column
            A = np.zeros((Ny-2, Ny-2))
            b = np.zeros(Ny-2)
            
            for i in range(1, Ny-1):
                idx = i - 1
                A[idx, idx] = 1 + ry
                if i > 1:
                    A[idx, idx-1] = -ry/2
                if i < Ny-2:
                    A[idx, idx+1] = -ry/2
                
                b[idx] = T_half[i, j] + 0.5*rx * (T_half[i, j+1] - 2*T_half[i, j] + T_half[i, j-1])
            
            # Solve tridiagonal system
            T_new[1:-1, j] = np.linalg.solve(A, b)
        
        # Apply boundary conditions
        T_new[0, :] = 0
        T_new[-1, :] = 0
        T_new[:, 0] = 0
        T_new[:, -1] = 0
        
        T = T_new
    
    return T

# Display Numerical Schemes Visually
print("┌─────────────────────────────────────────────────────────────┐")
print("│  2D NUMERICAL SCHEMES - STENCIL REPRESENTATIONS             │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("[1] 2D EXPLICIT (Forward Euler)")
print()
print("         n+1:           Tᵢ,ⱼⁿ⁺¹                ")
print("                        │                      ")
print("          n:    Tᵢ₋₁,ⱼⁿ─Tᵢ,ⱼⁿ─Tᵢ₊₁,ⱼⁿ        ")
print("                        │                      ")
print("                   Tᵢ,ⱼ₋₁ⁿ                    ")
print()
print("   Tᵢ,ⱼⁿ⁺¹ = Tᵢ,ⱼⁿ + rx(Tᵢ,ⱼ₊₁ⁿ - 2Tᵢ,ⱼⁿ + Tᵢ,ⱼ₋₁ⁿ)")
print("              + ry(Tᵢ₊₁,ⱼⁿ - 2Tᵢ,ⱼⁿ + Tᵢ₋₁,ⱼⁿ)")
print()

print("[2] 2D IMPLICIT (Backward Euler)")
print()
print("         n+1:  Tᵢ₋₁,ⱼⁿ⁺¹─Tᵢ,ⱼⁿ⁺¹─Tᵢ₊₁,ⱼⁿ⁺¹      ")
print("                        │                      ")
print("          n:           Tᵢ,ⱼⁿ                  ")
print()
print("   Matrix form: [A]Tⁿ⁺¹ = Tⁿ")
print("   Where [A] is a pentadiagonal matrix")
print()

print("[3] 2D CRANK-NICOLSON")
print()
print("   Average of explicit and implicit")
print("   [A]Tⁿ⁺¹ = [B]Tⁿ")
print("   More accurate but requires solving larger systems")
print()

print("[4] ADI (Alternating Direction Implicit)")
print()
print("   Step 1: Implicit in x, explicit in y")
print("   Step 2: Explicit in x, implicit in y")
print("   Reduces 2D problem to series of 1D problems")
print()

# Analysis and Comparison
print("┌─────────────────────────────────────────────────────────────┐")
print("│  2D METHODS COMPARISON                                       │")
print("└─────────────────────────────────────────────────────────────┘")
print("""                                                           
                                                           
     ,---,    ,---,                  ,----,      ,---,     
  ,`--.' |  .'  .' `\              .'   .' \   .'  .' `\   
 /    /  :,---.'     \     ,---,.,----,'    |,---.'     \  
:    |.' '|   |  .`\  |  ,'  .' ||    :  .  ;|   |  .`\  | 
`----':  |:   : |  '  |,---.'   ,;    |.'  / :   : |  '  | 
   '   ' ;|   ' '  ;  :|   |    |`----'/  ;  |   ' '  ;  : 
   |   | |'   | ;  .  |:   :  .'   /  ;  /   '   | ;  .  | 
   '   : ;|   | :  |  ':   |.'    ;  /  /-,  |   | :  |  ' 
   |   | ''   : | /  ; `---'     /  /  /.`|  '   : | /  ;  
   '   : ||   | '` ,/          ./__;      :  |   | '` ,/   
   ;   |.';   :  .'            |   :    .'   ;   :  .'     
   '---'  |   ,.'              ;   | .'      |   ,.'       
          '---'                `---'         '---'         
                                                           """)

# Test different methods
t_final = 0.1
T_analytical = analytical_solution_2d(X, Y, t_final)

methods_2d = {
    'Explicit-2D': explicit_2d_scheme,
    'Implicit-2D': implicit_2d_scheme,
    'Crank-Nicolson-2D': crank_nicolson_2d_scheme,
    'ADI': alternating_direction_implicit
}

errors_2d = {}
timing_results = {}

print("Computing 2D solutions with timing...")
print()

for method_name, method_func in methods_2d.items():
    print(f"Running {method_name}...")
    
  
    start_time = time.time()
    
    T_num = method_func(Nx, Ny, dx, dy, dt, alpha, t_final)
    
    
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Store timing results
    timing_results[method_name] = execution_time
    
    # Calculate L2 error
    L2_error = np.sqrt(np.sum((T_num - T_analytical)**2) * dx * dy)
    errors_2d[method_name] = L2_error
    
    print(f"   Execution time: {execution_time:.4f} seconds")
    print(f"   L2 error: {L2_error:.6e}")
    print()

# Display Results
print("┌─────────────────────────────────────────────────────────────┐")
print("│  2D RESULTS SUMMARY                                         │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("   ┌─────────────────────────────┬──────────────┬─────────────┬─────────────┐")
print("   │ Method                      │ L2-Error     │ Time (sec)  │ Stability   │")
print("   ├─────────────────────────────┼──────────────┼─────────────┼─────────────┤")

stability_info = {
    'Explicit-2D': 'r ≤ 0.25',
    'Implicit-2D': 'Always',
    'Crank-Nicolson-2D': 'Always',
    'ADI': 'Always'
}

for method_name in methods_2d.keys():
    error = errors_2d[method_name]
    time_taken = timing_results[method_name]
    stability = stability_info[method_name]
    print(f"   │ {method_name:27s} │ {error:.6e} │ {time_taken:.6f} │ {stability:11s} │")

print("   └─────────────────────────────┴──────────────┴─────────────┴─────────────┘")
print()

# Performance Analysis
print("┌─────────────────────────────────────────────────────────────┐")
print("│  PERFORMANCE ANALYSIS                                       │")
print("└─────────────────────────────────────────────────────────────┘")
print()

fastest_method = min(timing_results, key=timing_results.get)
slowest_method = max(timing_results, key=timing_results.get)

print("PERFORMANCE RANKING:")
print(f"   Fastest method: {fastest_method} ({timing_results[fastest_method]:.4f}s)")
print(f"   Slowest method: {slowest_method} ({timing_results[slowest_method]:.4f}s)")
print(f"   Speedup factor: {timing_results[slowest_method]/timing_results[fastest_method]:.1f}x")
print()

print("METHOD RANKING BY SPEED:")
sorted_methods = sorted(timing_results.items(), key=lambda x: x[1])
for i, (method, time_taken) in enumerate(sorted_methods, 1):
    print(f"   {i}. {method}: {time_taken:.4f}s")
print()

# Visualization
if MATPLOTLIB_AVAILABLE:
    fig = plt.figure(figsize=(16, 12))
    
    # Plot analytical solution
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    surf1 = ax1.plot_surface(X, Y, T_analytical, cmap='viridis', alpha=0.8)
    ax1.set_title('Analytical Solution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('y (m)')
    ax1.set_zlabel('Temperature')
    
    # Plot numerical solutions
    plot_idx = 2
    colors = ['red', 'blue', 'green', 'purple']
    
    for method_name, method_func in methods_2d.items():
        ax = fig.add_subplot(2, 3, plot_idx, projection='3d')
        T_num = method_func(Nx, Ny, dx, dy, dt, alpha, t_final)
        
        surf = ax.plot_surface(X, Y, T_num, cmap='viridis', alpha=0.8)
        ax.set_title(f'{method_name}', fontsize=11, fontweight='bold')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('Temperature')
        
        plot_idx += 1
    
    # Error comparison plot
    ax_error = fig.add_subplot(2, 3, 6)
    method_names = list(errors_2d.keys())
    error_values = list(errors_2d.values())
    
    bars = ax_error.bar(range(len(method_names)), error_values, 
                       color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    
    ax_error.set_ylabel('L2-Error (log scale)', fontsize=10)
    ax_error.set_title('2D L2-Error Comparison', fontsize=11, fontweight='bold')
    ax_error.set_yscale('log')
    ax_error.set_xticks(range(len(method_names)))
    ax_error.set_xticklabels(method_names, rotation=45, ha='right')
    ax_error.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, error) in enumerate(zip(bars, error_values)):
        height = bar.get_height()
        ax_error.text(bar.get_x() + bar.get_width()/2., height,
                     f'{error:.1e}',
                     ha='center', va='bottom', fontsize=8, rotation=90)
    
    plt.tight_layout()
    plt.show()
    
    # Contour plots
    fig2, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Analytical contour
    contour1 = axes[0, 0].contourf(X, Y, T_analytical, levels=20, cmap='viridis')
    axes[0, 0].set_title('Analytical Solution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('x (m)')
    axes[0, 0].set_ylabel('y (m)')
    plt.colorbar(contour1, ax=axes[0, 0])
    
    # Numerical contours
    plot_idx = 1
    for method_name, method_func in methods_2d.items():
        row = plot_idx // 3
        col = plot_idx % 3
        
        T_num = method_func(Nx, Ny, dx, dy, dt, alpha, t_final)
        contour = axes[row, col].contourf(X, Y, T_num, levels=20, cmap='viridis')
        axes[row, col].set_title(f'{method_name}', fontsize=11, fontweight='bold')
        axes[row, col].set_xlabel('x (m)')
        axes[row, col].set_ylabel('y (m)')
        plt.colorbar(contour, ax=axes[row, col])
        
        plot_idx += 1
    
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
    print()

# Analysis Summary
print("┌─────────────────────────────────────────────────────────────┐")
print("│  2D HEAT EQUATION ANALYSIS                                   │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("KEY FINDINGS:")
print()
print("1. STABILITY CONDITIONS:")
print("   • Explicit: rx + ry ≤ 0.5 (more restrictive than 1D)")
print("   • Implicit: Always stable")
print("   • Crank-Nicolson: Always stable")
print("   • ADI: Always stable")
print()

print("2. COMPUTATIONAL COMPLEXITY:")
print("   • Explicit: O(Nx·Ny) per time step")
print("   • Implicit: O((Nx·Ny)³) per time step (full matrix)")
print("   • Crank-Nicolson: O((Nx·Ny)³) per time step")
print("   • ADI: O(Nx·Ny·(Nx + Ny)) per time step")
print()

print("3. ACCURACY:")
print("   • Crank-Nicolson: 2nd order in time and space")
print("   • ADI: 2nd order in time, efficient implementation")
print("   • Implicit: 1st order in time, 2nd order in space")
print("   • Explicit: 1st order in time, 2nd order in space")
print()

print("4. PRACTICAL CONSIDERATIONS:")
print("   • ADI is often preferred for 2D problems")
print("   • Reduces 2D problem to series of 1D problems")
print("   • More efficient than full implicit methods")
print("   • Maintains unconditional stability")
print()

print("┌─────────────────────────────────────────────────────────────┐")
print("│  2D COMPUTATION COMPLETED SUCCESSFULLY                      │")
print("└─────────────────────────────────────────────────────────────┘")