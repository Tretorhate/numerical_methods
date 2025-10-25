import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import pandas as pd

class LaplaceMixedBCSolver:
    """
    Solver for Laplace equation with mixed Dirichlet and Neumann boundary conditions
    Domain: Unit square [0,1] x [0,1]
    
    Boundary Conditions:
    - Dirichlet: bottom (y=0) and left (x=0)
    - Neumann: top (y=1) and right (x=1)
    
    Analytical solution: u_exact(x,y) = sin(πx) * exp(-πy)
    """
    
    def __init__(self, N):
        """
        Initialize solver with grid size N
        Grid spacing h = 1/N
        """
        self.N = N
        self.h = 1.0 / N
        
        # Create grid points (including boundaries)
        self.x = np.linspace(0, 1, N+1)
        self.y = np.linspace(0, 1, N+1)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
        # Number of interior points plus boundary points with Neumann conditions
        self.nx_interior = N - 1  # Interior points in x direction
        self.ny_interior = N - 1  # Interior points in y direction
        
        print(f"Grid size: {N+1} x {N+1}")
        print(f"Grid spacing h: {self.h:.6f}")
        print(f"Interior points: {self.nx_interior} x {self.ny_interior}")
    
    def analytical_solution(self, x, y):
        """
        Analytical solution: u_exact(x,y) = sin(πx) * exp(-πy)
        """
        return np.sin(np.pi * x) * np.exp(-np.pi * y)
    
    def boundary_conditions(self):
        """
        Extract boundary conditions from analytical solution:
        
        Dirichlet boundaries:
        - Bottom (y=0): u(x,0) = sin(πx)
        - Left (x=0): u(0,y) = 0
        
        Neumann boundaries:
        - Top (y=1): ∂u/∂y(x,1) = -π*sin(πx)*exp(-π)
        - Right (x=1): ∂u/∂x(1,y) = -π*exp(-πy)
        """
        # Dirichlet BC
        u_bottom = np.sin(np.pi * self.x)  # u(x,0) = sin(πx)
        u_left = np.zeros(len(self.y))     # u(0,y) = 0
        
        # Neumann BC
        dudx_right = -np.pi * np.exp(-np.pi * self.y)  # ∂u/∂x(1,y) = -π*exp(-πy)
        dudy_top = -np.pi * np.sin(np.pi * self.x) * np.exp(-np.pi)  # ∂u/∂y(x,1) = -π*sin(πx)*exp(-π)
        
        return u_bottom, u_left, dudx_right, dudy_top
    
    def setup_linear_system(self):
        """
        Setup the linear system Au = b for finite difference discretization
        
        For interior points: (u_{i+1,j} - 2u_{i,j} + u_{i-1,j})/h² + (u_{i,j+1} - 2u_{i,j} + u_{i,j-1})/h² = 0
        
        This gives us the 5-point stencil:
        [0, 1, 0]
        [1,-4, 1] * (1/h²)
        [0, 1, 0]
        """
        # Total number of unknowns (interior points + some boundary points)
        total_points = (self.N + 1) * (self.N + 1)
        
        # Create coefficient matrix A and right-hand side vector b
        A = np.zeros((total_points, total_points))
        b = np.zeros(total_points)
        
        # Get boundary conditions
        u_bottom, u_left, dudx_right, dudy_top = self.boundary_conditions()
        
        # Helper function to convert (i,j) grid indices to linear index
        def idx(i, j):
            return i * (self.N + 1) + j
        
        # Process each grid point
        for i in range(self.N + 1):  # y-direction (rows)
            for j in range(self.N + 1):  # x-direction (columns)
                linear_idx = idx(i, j)
                
                # Bottom boundary (y = 0): Dirichlet BC
                if i == 0:
                    A[linear_idx, linear_idx] = 1.0
                    b[linear_idx] = u_bottom[j]
                
                # Left boundary (x = 0): Dirichlet BC
                elif j == 0:
                    A[linear_idx, linear_idx] = 1.0
                    b[linear_idx] = u_left[i]
                
                # Top boundary (y = 1): Neumann BC
                elif i == self.N:
                    # Use backward difference for ∂u/∂y ≈ (u_{i,j} - u_{i-1,j})/h = dudy_top[j]
                    A[linear_idx, linear_idx] = 1.0
                    A[linear_idx, idx(i-1, j)] = -1.0
                    b[linear_idx] = self.h * dudy_top[j]
                
                # Right boundary (x = 1): Neumann BC  
                elif j == self.N:
                    # Use backward difference for ∂u/∂x ≈ (u_{i,j} - u_{i,j-1})/h = dudx_right[i]
                    A[linear_idx, linear_idx] = 1.0
                    A[linear_idx, idx(i, j-1)] = -1.0
                    b[linear_idx] = self.h * dudx_right[i]
                
                # Interior points: 5-point finite difference stencil
                else:
                    # Central point coefficient
                    A[linear_idx, linear_idx] = -4.0 / (self.h * self.h)
                    
                    # Neighboring points
                    A[linear_idx, idx(i-1, j)] = 1.0 / (self.h * self.h)  # bottom
                    A[linear_idx, idx(i+1, j)] = 1.0 / (self.h * self.h)  # top
                    A[linear_idx, idx(i, j-1)] = 1.0 / (self.h * self.h)  # left
                    A[linear_idx, idx(i, j+1)] = 1.0 / (self.h * self.h)  # right
                    
                    b[linear_idx] = 0.0  # RHS of Laplace equation
        
        return A, b
    
    def solve(self, method='direct'):
        """
        Solve the linear system using different methods
        
        Parameters:
        method: str - 'direct', 'jacobi', 'gauss_seidel', 'sor'
        """
        print("Setting up linear system...")
        A, b = self.setup_linear_system()
        
        if method == 'direct':
            print("Solving using LU decomposition (direct method)...")
            u_solution = np.linalg.solve(A, b)  # Uses LAPACK's LU decomposition with partial pivoting
        
        elif method == 'jacobi':
            print("Solving using Jacobi iterative method...")
            u_solution = self.solve_jacobi(A, b)
        
        elif method == 'gauss_seidel':
            print("Solving using Gauss-Seidel iterative method...")
            u_solution = self.solve_gauss_seidel(A, b)
            
        elif method == 'sor':
            print("Solving using SOR (Successive Over-Relaxation) method...")
            u_solution = self.solve_sor(A, b)
        
        else:
            raise ValueError("Method must be 'direct', 'jacobi', 'gauss_seidel', or 'sor'")
        
        # Reshape to grid
        self.u_numerical = u_solution.reshape((self.N + 1, self.N + 1))
        
        # Compute analytical solution for comparison
        self.u_analytical = self.analytical_solution(self.X, self.Y)
        
        return self.u_numerical
    
    def solve_jacobi(self, A, b, max_iter=10000, tol=1e-10):
        """
        Jacobi iterative method: x^(k+1) = D^(-1)(b - (L+U)x^(k))
        where A = D + L + U (diagonal + lower + upper)
        """
        n = len(b)
        x = np.zeros(n)  # Initial guess
        x_new = np.zeros(n)
        
        # Extract diagonal, lower, and upper parts
        D = np.diag(np.diag(A))
        L_plus_U = A - D
        
        print(f"Jacobi iteration: tolerance = {tol}, max_iter = {max_iter}")
        
        for iteration in range(max_iter):
            # Jacobi update: x^(k+1) = D^(-1)(b - (L+U)x^(k))
            x_new = np.linalg.solve(D, b - L_plus_U @ x)
            
            # Check convergence
            residual = np.linalg.norm(x_new - x)
            if iteration % 1000 == 0:
                print(f"  Iteration {iteration}: residual = {residual:.2e}")
            
            if residual < tol:
                print(f"  Converged after {iteration} iterations")
                return x_new
            
            x = x_new.copy()
        
        print(f"  Warning: Maximum iterations ({max_iter}) reached")
        return x_new
    
    def solve_gauss_seidel(self, A, b, max_iter=10000, tol=1e-10):
        """
        Gauss-Seidel iterative method: (D+L)x^(k+1) = b - U*x^(k)
        Uses updated values immediately as they become available
        """
        n = len(b)
        x = np.zeros(n)  # Initial guess
        
        print(f"Gauss-Seidel iteration: tolerance = {tol}, max_iter = {max_iter}")
        
        for iteration in range(max_iter):
            x_old = x.copy()
            
            # Update each component using most recent values
            for i in range(n):
                sum1 = np.dot(A[i, :i], x[:i])      # Use new x values
                sum2 = np.dot(A[i, i+1:], x_old[i+1:])  # Use old x values
                x[i] = (b[i] - sum1 - sum2) / A[i, i]
            
            # Check convergence
            residual = np.linalg.norm(x - x_old)
            if iteration % 1000 == 0:
                print(f"  Iteration {iteration}: residual = {residual:.2e}")
            
            if residual < tol:
                print(f"  Converged after {iteration} iterations")
                return x
        
        print(f"  Warning: Maximum iterations ({max_iter}) reached")
        return x
    
    def solve_sor(self, A, b, omega=1.5, max_iter=10000, tol=1e-10):
        """
        SOR (Successive Over-Relaxation) method
        x_i^(k+1) = (1-ω)x_i^(k) + (ω/a_ii)[b_i - Σ(a_ij*x_j^(k+1)) - Σ(a_ij*x_j^(k))]
        
        ω = 1: Gauss-Seidel
        ω ∈ (1,2): Over-relaxation (faster convergence for many problems)
        ω ∈ (0,1): Under-relaxation (more stable but slower)
        """
        n = len(b)
        x = np.zeros(n)  # Initial guess
        
        print(f"SOR iteration: ω = {omega}, tolerance = {tol}, max_iter = {max_iter}")
        
        for iteration in range(max_iter):
            x_old = x.copy()
            
            # SOR update for each component
            for i in range(n):
                sum1 = np.dot(A[i, :i], x[:i])      # Use new x values
                sum2 = np.dot(A[i, i+1:], x_old[i+1:])  # Use old x values
                
                # Gauss-Seidel update
                x_gs = (b[i] - sum1 - sum2) / A[i, i]
                
                # SOR relaxation
                x[i] = (1 - omega) * x_old[i] + omega * x_gs
            
            # Check convergence
            residual = np.linalg.norm(x - x_old)
            if iteration % 1000 == 0:
                print(f"  Iteration {iteration}: residual = {residual:.2e}")
            
            if residual < tol:
                print(f"  Converged after {iteration} iterations")
                return x
        
        print(f"  Warning: Maximum iterations ({max_iter}) reached")
        return x
    
    def compute_errors(self):
        """
        Compute various error norms
        """
        if not hasattr(self, 'u_numerical'):
            raise ValueError("Must solve the system first")
        
        error = np.abs(self.u_numerical - self.u_analytical)
        
        # Maximum error (L∞ norm)
        self.error_inf = np.max(error)
        
        # L2 norm error
        self.error_l2 = np.sqrt(np.sum(error**2) * self.h**2)
        
        # Relative errors
        u_max = np.max(np.abs(self.u_analytical))
        self.relative_error_inf = self.error_inf / u_max
        self.relative_error_l2 = self.error_l2 / np.sqrt(np.sum(self.u_analytical**2) * self.h**2)
        
        return {
            'L_inf_error': self.error_inf,
            'L2_error': self.error_l2,
            'relative_L_inf': self.relative_error_inf,
            'relative_L2': self.relative_error_l2
        }
    
    def plot_results(self):
        """
        Create comprehensive plots of results
        """
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Numerical solution
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        surf1 = ax1.plot_surface(self.X, self.Y, self.u_numerical, cmap='viridis', alpha=0.8)
        ax1.set_title(f'Numerical Solution (N={self.N})')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_zlabel('u')
        
        # 2. Analytical solution
        ax2 = fig.add_subplot(2, 3, 2, projection='3d')
        surf2 = ax2.plot_surface(self.X, self.Y, self.u_analytical, cmap='viridis', alpha=0.8)
        ax2.set_title('Analytical Solution')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_zlabel('u')
        
        # 3. Error distribution
        ax3 = fig.add_subplot(2, 3, 3, projection='3d')
        error = np.abs(self.u_numerical - self.u_analytical)
        surf3 = ax3.plot_surface(self.X, self.Y, error, cmap='Reds', alpha=0.8)
        ax3.set_title(f'Absolute Error (Max: {self.error_inf:.2e})')
        ax3.set_xlabel('x')
        ax3.set_ylabel('y')
        ax3.set_zlabel('|error|')
        
        # 4. Contour plot of numerical solution
        ax4 = fig.add_subplot(2, 3, 4)
        contour1 = ax4.contour(self.X, self.Y, self.u_numerical, levels=20)
        ax4.clabel(contour1, inline=True, fontsize=8)
        ax4.set_title('Numerical Solution (Contours)')
        ax4.set_xlabel('x')
        ax4.set_ylabel('y')
        ax4.axis('equal')
        
        # 5. Contour plot of analytical solution
        ax5 = fig.add_subplot(2, 3, 5)
        contour2 = ax5.contour(self.X, self.Y, self.u_analytical, levels=20)
        ax5.clabel(contour2, inline=True, fontsize=8)
        ax5.set_title('Analytical Solution (Contours)')
        ax5.set_xlabel('x')
        ax5.set_ylabel('y')
        ax5.axis('equal')
        
        # 6. Error contour plot
        ax6 = fig.add_subplot(2, 3, 6)
        contour3 = ax6.contourf(self.X, self.Y, error, levels=20, cmap='Reds')
        plt.colorbar(contour3, ax=ax6)
        ax6.set_title('Absolute Error Distribution')
        ax6.set_xlabel('x')
        ax6.set_ylabel('y')
        ax6.axis('equal')
        
        plt.tight_layout()
        plt.show()
        
        return fig

def convergence_study():
    """
    Perform convergence study for different mesh sizes
    """
    N_values = [20, 40, 80, 160]
    results = []
    
    print("=" * 60)
    print("CONVERGENCE STUDY")
    print("=" * 60)
    
    for N in N_values:
        print(f"\n--- Solving for N = {N} ---")
        
        # Solve problem
        solver = LaplaceMixedBCSolver(N)
        solver.solve()
        errors = solver.compute_errors()
        
        results.append({
            'N': N,
            'h': solver.h,
            'L_inf_error': errors['L_inf_error'],
            'L2_error': errors['L2_error'],
            'relative_L_inf': errors['relative_L_inf'],
            'relative_L2': errors['relative_L2']
        })
        
        print(f"Grid spacing h: {solver.h:.6f}")
        print(f"L∞ error: {errors['L_inf_error']:.6e}")
        print(f"L2 error: {errors['L2_error']:.6e}")
        print(f"Relative L∞ error: {errors['relative_L_inf']:.6e}")
        print(f"Relative L2 error: {errors['relative_L2']:.6e}")
    
    # Convert to DataFrame for better display
    df = pd.DataFrame(results)
    
    # Compute convergence rates
    convergence_rates = []
    for i in range(1, len(N_values)):
        h1, h2 = df.iloc[i-1]['h'], df.iloc[i]['h']
        e1, e2 = df.iloc[i-1]['L_inf_error'], df.iloc[i]['L_inf_error']
        
        # Convergence rate: error ~ h^p, so p = log(e1/e2) / log(h1/h2)
        rate = np.log(e1 / e2) / np.log(h1 / h2)
        convergence_rates.append(rate)
    
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS TABLE")
    print("=" * 60)
    print(df.to_string(index=False, float_format='%.6e'))
    
    print(f"\nConvergence rates (L∞ error): {convergence_rates}")
    print(f"Expected second-order convergence: rates ≈ 2.0")
    
    # Plot convergence
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.loglog(df['h'], df['L_inf_error'], 'bo-', label='L∞ error')
    plt.loglog(df['h'], df['L2_error'], 'rs-', label='L2 error')
    plt.loglog(df['h'], df['h']**2, 'k--', label='h² (second order)')
    plt.xlabel('Grid spacing h')
    plt.ylabel('Error')
    plt.title('Error vs Grid Spacing')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.semilogy(df['N'], df['L_inf_error'], 'bo-', label='L∞ error')
    plt.semilogy(df['N'], df['L2_error'], 'rs-', label='L2 error')
    plt.xlabel('Grid points N')
    plt.ylabel('Error')
    plt.title('Error vs Grid Resolution')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return df

def method_comparison():
    """
    Compare different solution methods for the same problem
    """
    print("=" * 80)
    print("COMPARISON OF SOLUTION METHODS")
    print("=" * 80)
    
    N = 40  # Medium-sized problem for comparison
    methods = ['direct', 'jacobi', 'gauss_seidel', 'sor']
    results = {}
    
    for method in methods:
        print(f"\n{'-'*50}")
        print(f"Method: {method.upper()}")
        print(f"{'-'*50}")
        
        import time
        solver = LaplaceMixedBCSolver(N)
        
        start_time = time.time()
        try:
            solver.solve(method=method)
            solve_time = time.time() - start_time
            errors = solver.compute_errors()
            
            results[method] = {
                'time': solve_time,
                'L_inf_error': errors['L_inf_error'],
                'L2_error': errors['L2_error'],
                'success': True
            }
            
            print(f"Solution time: {solve_time:.3f} seconds")
            print(f"L∞ error: {errors['L_inf_error']:.6e}")
            print(f"L2 error: {errors['L2_error']:.6e}")
            
        except Exception as e:
            print(f"Method failed: {e}")
            results[method] = {'success': False, 'error': str(e)}
    
    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Method':<15} {'Time (s)':<12} {'L∞ Error':<15} {'L2 Error':<15} {'Status'}")
    print("-" * 80)
    
    for method, data in results.items():
        if data['success']:
            print(f"{method:<15} {data['time']:<12.3f} {data['L_inf_error']:<15.6e} {data['L2_error']:<15.6e} {'Success'}")
        else:
            print(f"{method:<15} {'N/A':<12} {'N/A':<15} {'N/A':<15} {'Failed'}")
    
    return results
if __name__ == "__main__":
    print("SOLVING LAPLACE EQUATION WITH MIXED BOUNDARY CONDITIONS")
    print("=" * 60)
    print("Problem: ∇²u = 0 in unit square [0,1]×[0,1]")
    print("Analytical solution: u(x,y) = sin(πx) * exp(-πy)")
    print("Boundary conditions:")
    print("  - Dirichlet: bottom (y=0) and left (x=0)")
    print("  - Neumann: top (y=1) and right (x=1)")
    print("=" * 60)
    
    # Individual solution example
    print("\nSolving example problem with N=40...")
    solver = LaplaceMixedBCSolver(40)
    solver.solve(method='direct')
    solver.plot_results()
    
    # Perform convergence study
    print("\nPerforming convergence study...")
    convergence_study()
    
    # Compare different solution methods
    print("\nComparing different solution methods...")
    method_comparison()