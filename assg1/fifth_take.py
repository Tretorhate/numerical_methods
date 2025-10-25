import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import pandas as pd

class LaplaceMixedBCSolver:
    """
    Laplace eq - heat spread in square plate
    
    Boundaries:
    - Fixed temp (Dirichlet): bottom, left
    - Heat flow (Neumann): top, right
    
    Can check against: u(x,y) = sin(πx) * exp(-πy)
    """
    
    def __init__(self, N, method='direct', tolerance=1e-6, max_iterations=1000):
        """
        Grid setup - divide square into points
        
        N : int
            Grid size (more points = more accurate + slower)
        method : str
            'direct' = fast but memory heavy
            'liebmann' = slower but memory efficient
        tolerance : float
            Accuracy target for Liebmann
        max_iterations : int
            Iteration limit for Liebmann
        """
        self.N = N
        self.h = 1.0 / N
        self.method = method.lower()
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        
        if self.method not in ['direct', 'liebmann']:
            raise ValueError("Method must be either 'direct' or 'liebmann'")
        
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
        print(f"Solution method: {self.method}")
    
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
        Convert to discrete problem
        Each point uses 5-point stencil:
           [0, 1, 0]
           [1,-4, 1] * (1/h²)  # center point + 4 neighbors
           [0, 1, 0]           
        """
        """
        Sets up the discrete linear system Au = b for solving the Laplace equation with mixed boundary conditions.
        
        How it works:
        1. Creates a system of equations where each grid point is represented by one equation.
        2. For interior points (i,j), applies the 5-point finite difference stencil:
           - Uses second-order central differences to approximate ∂²u/∂x² + ∂²u/∂y² = 0
           - Each interior point u[i,j] is related to its 4 neighbors by:
             (u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1] - 4u[i,j])/h² = 0
        
        3. Handles boundary conditions:
           - Dirichlet (bottom/left): Sets u directly to known values
             * Bottom (y=0): u = sin(πx)
             * Left (x=0): u = 0
           
           - Neumann (top/right): Uses first-order backward differences
             * Top (y=1): (u[N,j] - u[N-1,j])/h = -π*sin(πx)*exp(-π)
             * Right (x=1): (u[i,N] - u[i,N-1])/h = -π*exp(-πy)
        
        4. System organization:
           - Matrix A: Coefficient matrix (size: total_points × total_points)
             * Diagonal contains main coefficients
             * Off-diagonals contain neighbor coefficients
           - Vector b: Right-hand side, contains:
             * Boundary condition values
             * Zeros for interior points (since Laplace eq = 0)
           
        5. Linear indexing:
           - Converts 2D grid positions (i,j) to 1D index for the linear system
           - Index = i*(N+1) + j where i is row (y) and j is column (x)
        
        Returns:
            tuple: (A, b)
            - A: Coefficient matrix (sparse format)
            - b: Right-hand side vector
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
    
    def solve_liebmann(self):
        """
        Iterative solution - average neighbors
        Keep updating until values stabilize
        Slower but uses less memory than direct
        """
        # Initialize solution array
        u = np.zeros((self.N + 1, self.N + 1))
        
        # Get boundary conditions
        u_bottom, u_left, dudx_right, dudy_top = self.boundary_conditions()
        
        # Set Dirichlet boundary conditions
        u[0, :] = u_bottom  # Bottom boundary
        u[:, 0] = u_left    # Left boundary
        
        # Initialize iteration variables
        max_diff = float('inf')
        iterations = 0
        h = self.h
        
        print("Starting Liebmann's iteration method...")
        
        while max_diff > self.tolerance and iterations < self.max_iterations:
            max_diff = 0.0
            
            # Update interior points and Neumann boundaries
            for i in range(1, self.N + 1):
                for j in range(1, self.N + 1):
                    old_value = u[i, j]
                    
                    if i == self.N and j < self.N:  # Top boundary (Neumann)
                        u[i, j] = u[i-1, j] + h * dudy_top[j]
                    elif j == self.N and i < self.N:  # Right boundary (Neumann)
                        u[i, j] = u[i, j-1] + h * dudx_right[i]
                    elif i < self.N and j < self.N:  # Interior points
                        u[i, j] = 0.25 * (
                            u[i+1, j] + u[i-1, j] +  # Vertical neighbors
                            u[i, j+1] + u[i, j-1]    # Horizontal neighbors
                        )
                    
                    # Update maximum difference
                    max_diff = max(max_diff, abs(u[i, j] - old_value))
            
            iterations += 1
            if iterations % 100 == 0:
                print(f"Iteration {iterations}: max change = {max_diff:.2e}")
        
        if iterations >= self.max_iterations:
            print(f"Warning: Maximum iterations ({self.max_iterations}) reached")
            print(f"Final maximum change: {max_diff:.2e}")
        else:
            print(f"Converged in {iterations} iterations")
            print(f"Final maximum change: {max_diff:.2e}")
        
        return u

    def solve(self):
        """
        Solve the linear system and reshape solution to grid
        """
        if self.method == 'direct':
            print("Setting up linear system for direct solve...")
            A, b = self.setup_linear_system()
            
            print("Solving linear system using direct method...")
            u_solution = np.linalg.solve(A, b)
            self.u_numerical = u_solution.reshape((self.N + 1, self.N + 1))
        else:  # liebmann method
            print("Solving using Liebmann's method...")
            self.u_numerical = self.solve_liebmann()
        
        # Compute analytical solution for comparison
        self.u_analytical = self.analytical_solution(self.X, self.Y)
        
        return self.u_numerical
    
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
    Test different grid sizes
    Track error reduction
    Should see h² convergence rate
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

# Main execution
if __name__ == "__main__":
    # Individual solution example
    print("SOLVING LAPLACE EQUATION WITH MIXED BOUNDARY CONDITIONS")
    print("=" * 60)
    print("Problem: ∇²u = 0 in unit square [0,1]×[0,1]")
    print("Analytical solution: u(x,y) = sin(πx) * exp(-πy)")
    print("Boundary conditions:")
    print("  - Dirichlet: bottom (y=0) and left (x=0)")
    print("  - Neumann: top (y=1) and right (x=1)")
    print("=" * 60)
    
    # Compare direct and Liebmann's methods
    N = 80
    print("\nComparing solution methods for N=80:")
    
    # Direct method
    print("\n1. Direct (LU) Method:")
    direct_solver = LaplaceMixedBCSolver(N, method='direct')
    direct_solver.solve()
    direct_errors = direct_solver.compute_errors()
    
    print(f"Results (Direct Method):")
    print(f"Maximum absolute error: {direct_errors['L_inf_error']:.6e}")
    print(f"L2 error: {direct_errors['L2_error']:.6e}")
    print(f"Relative L∞ error: {direct_errors['relative_L_inf']:.6e}")
    
    # Liebmann's method
    print("\n2. Liebmann's Method:")
    liebmann_solver = LaplaceMixedBCSolver(N, method='liebmann', tolerance=1e-6)
    liebmann_solver.solve()
    liebmann_errors = liebmann_solver.compute_errors()
    
    print(f"\nResults (Liebmann's Method):")
    print(f"Maximum absolute error: {liebmann_errors['L_inf_error']:.6e}")
    print(f"L2 error: {liebmann_errors['L2_error']:.6e}")
    print(f"Relative L∞ error: {liebmann_errors['relative_L_inf']:.6e}")
    
    # Create plots for both methods
    print("\nGenerating plots for both methods...")
    direct_solver.plot_results()
    liebmann_solver.plot_results()
    
    # Convergence study (using direct method)
    print("\nPerforming convergence study using direct method...")
    convergence_results = convergence_study()