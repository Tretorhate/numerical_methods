import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import json

class GraphicalLPSolver:
    """Solver for 2-variable LP problems using graphical method"""
    
    def __init__(self, objective, constraints, bounds, obj_type='max'):
        """
        objective: [c1, c2] coefficients
        constraints: list of [a, b, sign, rhs] where sign is '<=', '>=', or '='
        bounds: [(x1_min, x1_max), (x2_min, x2_max)]
        obj_type: 'max' or 'min'
        """
        self.c = np.array(objective)
        self.constraints = constraints
        self.bounds = bounds
        self.obj_type = obj_type
        
    def plot_constraints(self, ax, x_range):
        """Plot constraint lines and shade feasible region"""
        x = np.linspace(x_range[0], x_range[1], 1000)
        
        # Plot each constraint
        for i, (a, b, sign, rhs) in enumerate(self.constraints):
            if b != 0:
                y = (rhs - a * x) / b
                ax.plot(x, y, label=f'{a}x₁ + {b}x₂ {sign} {rhs}')
            else:
                # Vertical line
                ax.axvline(x=rhs/a, label=f'{a}x₁ {sign} {rhs}')
        
        # Add bounds
        ax.axhline(y=self.bounds[1][0], color='gray', linestyle='--', alpha=0.5, label=f'x₂ ≥ {self.bounds[1][0]}')
        ax.axvline(x=self.bounds[0][0], color='gray', linestyle='--', alpha=0.5, label=f'x₁ ≥ {self.bounds[0][0]}')
        
    def find_vertices(self):
        """Find intersection points (vertices of feasible region)"""
        vertices = []
        n = len(self.constraints)
        
        # Add boundary intersections
        for i in range(n):
            for j in range(i+1, n):
                vertex = self._intersection(self.constraints[i], self.constraints[j])
                if vertex and self._is_feasible(vertex):
                    vertices.append(vertex)
        
        # Add axis intersections
        for constraint in self.constraints:
            # x1-axis
            if constraint[1] != 0:
                x1 = constraint[3] / constraint[0] if constraint[0] != 0 else 0
                vertex = (x1, 0)
                if self._is_feasible(vertex):
                    vertices.append(vertex)
            # x2-axis
            if constraint[0] != 0:
                x2 = constraint[3] / constraint[1] if constraint[1] != 0 else 0
                vertex = (0, x2)
                if self._is_feasible(vertex):
                    vertices.append(vertex)
        
        # Add origin if feasible
        if self._is_feasible((0, 0)):
            vertices.append((0, 0))
        
        # Remove duplicates
        vertices = list(set([(round(v[0], 6), round(v[1], 6)) for v in vertices]))
        return vertices
    
    def _intersection(self, c1, c2):
        """Find intersection of two constraint lines"""
        a1, b1, _, rhs1 = c1
        a2, b2, _, rhs2 = c2
        
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-10:
            return None
        
        x1 = (rhs1 * b2 - rhs2 * b1) / det
        x2 = (a1 * rhs2 - a2 * rhs1) / det
        
        return (x1, x2)
    
    def _is_feasible(self, point):
        """Check if point satisfies all constraints"""
        x1, x2 = point
        
        # Check bounds
        if x1 < self.bounds[0][0] or x2 < self.bounds[1][0]:
            return False
        if self.bounds[0][1] and x1 > self.bounds[0][1]:
            return False
        if self.bounds[1][1] and x2 > self.bounds[1][1]:
            return False
        
        # Check constraints
        for a, b, sign, rhs in self.constraints:
            value = a * x1 + b * x2
            if sign == '<=' and value > rhs + 1e-6:
                return False
            elif sign == '>=' and value < rhs - 1e-6:
                return False
            elif sign == '=' and abs(value - rhs) > 1e-6:
                return False
        
        return True
    
    def solve(self, plot=True):
        """Solve the LP problem"""
        vertices = self.find_vertices()
        
        if not vertices:
            return None, None, "No feasible solution"
        
        # Evaluate objective at each vertex
        results = []
        for v in vertices:
            obj_value = self.c[0] * v[0] + self.c[1] * v[1]
            results.append((v, obj_value))
        
        # Find optimal
        if self.obj_type == 'max':
            optimal = max(results, key=lambda x: x[1])
        else:
            optimal = min(results, key=lambda x: x[1])
        
        if plot:
            self.plot_solution(vertices, optimal)
        
        return optimal[0], optimal[1], results
    
    def plot_solution(self, vertices, optimal):
        """Plot the feasible region and optimal solution"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Determine plot range
        all_x = [v[0] for v in vertices]
        all_y = [v[1] for v in vertices]
        x_range = [min(0, min(all_x))-5, max(all_x)+5]
        y_range = [min(0, min(all_y))-5, max(all_y)+5]
        
        # Plot constraints
        self.plot_constraints(ax, x_range)
        
        # Shade feasible region
        if len(vertices) >= 3:
            vertices_sorted = self._sort_vertices(vertices)
            poly = plt.Polygon(vertices_sorted, alpha=0.3, color='green', label='Feasible Region')
            ax.add_patch(poly)
        
        # Plot vertices
        for v in vertices:
            ax.plot(v[0], v[1], 'ko', markersize=8)
            ax.annotate(f'({v[0]:.1f}, {v[1]:.1f})', v, xytext=(5, 5), textcoords='offset points')
        
        # Highlight optimal
        ax.plot(optimal[0][0], optimal[0][1], 'r*', markersize=20, label=f'Optimal: ({optimal[0][0]:.2f}, {optimal[0][1]:.2f}), Z={optimal[1]:.2f}')
        
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Linear Programming: {self.obj_type.upper()} z = {self.c[0]}x₁ + {self.c[1]}x₂')
        plt.tight_layout()
        plt.show()
    
    def _sort_vertices(self, vertices):
        """Sort vertices in counterclockwise order"""
        center = np.mean(vertices, axis=0)
        angles = [np.arctan2(v[1]-center[1], v[0]-center[0]) for v in vertices]
        return [v for _, v in sorted(zip(angles, vertices))]


class SimplexSolver:
    """Simplex method solver for LP problems"""
    
    def __init__(self, c, A, b, maximize=True):
        """
        max c^T x
        subject to Ax <= b, x >= 0
        """
        self.c_orig = np.array(c)
        self.A_orig = np.array(A)
        self.b = np.array(b)
        self.maximize = maximize
        self.m, self.n = self.A_orig.shape
        
    def solve(self, verbose=True):
        """Solve using simplex method"""
        # Convert to standard form
        c = -self.c_orig if self.maximize else self.c_orig
        A = np.hstack([self.A_orig, np.eye(self.m)])
        c = np.hstack([c, np.zeros(self.m)])
        
        # Initial basic feasible solution
        basis = list(range(self.n, self.n + self.m))
        
        iteration = 0
        if verbose:
            print("="*80)
            print("SIMPLEX METHOD")
            print("="*80)
            self._print_tableau(A, self.b, c, basis, iteration)
        
        while True:
            # Check optimality
            B = A[:, basis]
            y = np.linalg.solve(B.T, c[basis])
            reduced_costs = c - A.T @ y
            reduced_costs[basis] = 0.0
            
            if np.all(reduced_costs >= -1e-10):
                break
            
            # Select entering variable (most negative reduced cost)
            non_basis_indices = [j for j in range(A.shape[1]) if j not in basis and reduced_costs[j] < -1e-10]
            if not non_basis_indices:
                break
            entering = min(non_basis_indices, key=lambda j: reduced_costs[j])
            
            # Minimum ratio test for leaving variable
            direction = np.linalg.solve(B, A[:, entering])
            ratios = []
            x_basis = np.linalg.solve(B, self.b)
            for i in range(self.m):
                if direction[i] > 1e-10:
                    ratios.append((x_basis[i] / direction[i], i))
            
            if not ratios:
                return None, None, "Unbounded"
            
            _, leaving_idx = min(ratios)
            leaving = basis[leaving_idx]
            
            # Update basis
            basis[leaving_idx] = entering
            iteration += 1
            
            if verbose:
                print(f"\nEntering: x{entering+1}, Leaving: x{leaving+1}")
                self._print_tableau(A, self.b, c, basis, iteration)
        
        # Extract solution
        x = np.zeros(self.n + self.m)
        x_basis = np.linalg.solve(A[:, basis], self.b)
        for i, var in enumerate(basis):
            x[var] = x_basis[i]
        
        x_opt = x[:self.n]
        z_opt = self.c_orig @ x_opt
        
        if verbose:
            print("\n" + "="*80)
            print("OPTIMAL SOLUTION FOUND")
            print("="*80)
            print(f"Optimal x*: {x_opt}")
            print(f"Optimal Z*: {z_opt:.4f}")
            print("="*80)
        
        return x_opt, z_opt, "Optimal"
    
    def _print_tableau(self, A, b, c, basis, iteration):
        """Print simplex tableau"""
        print(f"\n--- Iteration {iteration} ---")
        print(f"Basis: {['x' + str(i+1) for i in basis]}")
        
    @staticmethod
    def from_json(filename):
        """Load problem from JSON file"""
        with open(filename, 'r') as f:
            data = json.load(f)
        return SimplexSolver(data['c'], data['A'], data['b'], 
                            maximize=data.get('maximize', True))


# ============================================================================
# SCENARIO SOLUTIONS
# ============================================================================

def solve_scenario_1():
    """Scenario 1: Server maintenance tasks"""
    print("\n" + "="*80)
    print("SCENARIO 1: Server Maintenance Tasks")
    print("="*80)
    
    # Decision variables: A, B
    # max 40A + 30B
    # s.t. 3A + 2B <= 120 (hours)
    #      2A + B <= 70 (risk)
    #      B >= 10
    #      A, B >= 0
    
    solver = GraphicalLPSolver(
        objective=[40, 30],
        constraints=[
            [3, 2, '<=', 120],  # hours
            [2, 1, '<=', 70],   # risk
            [0, 1, '>=', 10]    # min B
        ],
        bounds=[(0, None), (0, None)],
        obj_type='max'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    print(f"\nOptimal solution: A={optimal[0]:.2f}, B={optimal[1]:.2f}")
    print(f"Maximum profit: ${value:.2f}")
    print("\nAll vertices evaluated:")
    for v, obj in all_results:
        print(f"  ({v[0]:.2f}, {v[1]:.2f}) → Z = {obj:.2f}")


def solve_scenario_2():
    """Scenario 2: Software products"""
    print("\n" + "="*80)
    print("SCENARIO 2: Software Products")
    print("="*80)
    
    # max 4x1 + 6x2
    # s.t. 3x1 + 6x2 <= 36 (dev hours)
    #      x2 <= 8
    #      x1, x2 >= 0
    
    solver = GraphicalLPSolver(
        objective=[4, 6],
        constraints=[
            [3, 6, '<=', 36],
            [0, 1, '<=', 8]
        ],
        bounds=[(0, None), (0, None)],
        obj_type='max'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    print(f"\nOptimal solution: x1={optimal[0]:.2f}, x2={optimal[1]:.2f}")
    print(f"Maximum value: {value:.2f}")


def solve_scenario_3():
    """Scenario 3: Data center resources"""
    print("\n" + "="*80)
    print("SCENARIO 3: Data Center Resources")
    print("="*80)
    
    # max 5x1 + 4x2
    # s.t. x1 - x2 >= 2 (CPU >= storage + 2)
    #      x1 + x2 >= 6 (total >= 6)
    #      x1, x2 >= 0
    
    solver = GraphicalLPSolver(
        objective=[5, 4],
        constraints=[
            [1, -1, '>=', 2],
            [1, 1, '>=', 6]
        ],
        bounds=[(0, None), (0, None)],
        obj_type='max'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    print(f"\nOptimal solution: x1={optimal[0]:.2f}, x2={optimal[1]:.2f}")
    print(f"Maximum profit: {value:.2f}")


def solve_scenario_4():
    """Scenario 4: Cafeteria plans (minimization)"""
    print("\n" + "="*80)
    print("SCENARIO 4: Cafeteria Plans (Minimization)")
    print("="*80)
    
    # min 1000x1 + 1500x2
    # s.t. 2000x1 + 1000x2 >= 14000 (calories)
    #      30x1 + 60x2 >= 480 (protein)
    #      x1, x2 >= 0
    
    solver = GraphicalLPSolver(
        objective=[1000, 1500],
        constraints=[
            [2000, 1000, '>=', 14000],
            [30, 60, '>=', 480]
        ],
        bounds=[(0, None), (0, None)],
        obj_type='min'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    print(f"\nOptimal solution: x1={optimal[0]:.2f}, x2={optimal[1]:.2f}")
    print(f"Minimum cost: {value:.2f} tenge")


def solve_scenario_5():
    """Scenario 5: Student budget 1"""
    print("\n" + "="*80)
    print("SCENARIO 5: Student Budget Plan 1")
    print("="*80)
    
    # min 6x1 + x2
    # s.t. x1 + x2 <= 12000 (allowance)
    #      x1 >= 1200 (min meals)
    #      x2 >= 2*x1 (entertainment >= 2*meals)
    #      x1, x2 >= 0
    
    solver = GraphicalLPSolver(
        objective=[6, 1],
        constraints=[
            [1, 1, '<=', 12000],
            [1, 0, '>=', 1200],
            [-2, 1, '>=', 0]
        ],
        bounds=[(0, None), (0, None)],
        obj_type='min'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    print(f"\nOptimal solution: x1={optimal[0]:.2f}, x2={optimal[1]:.2f}")
    print(f"Minimum objective: {value:.2f}")


def solve_scenario_6():
    """Scenario 6: Student budget 2"""
    print("\n" + "="*80)
    print("SCENARIO 6: Student Budget Plan 2")
    print("="*80)
    
    # min x1 + x2
    # s.t. x1 + x2 <= 5000 (allowance)
    #      x1 >= 4000 (min meals)
    #      x2 >= 2*x1 (entertainment >= 2*meals)
    #      x1, x2 >= 0
    
    solver = GraphicalLPSolver(
        objective=[1, 1],
        constraints=[
            [1, 1, '<=', 5000],
            [1, 0, '>=', 4000],
            [-2, 1, '>=', 0]
        ],
        bounds=[(0, None), (0, None)],
        obj_type='min'
    )
    
    optimal, value, all_results = solver.solve(plot=True)
    if optimal:
        print(f"\nOptimal solution: x1={optimal[0]:.2f}, x2={optimal[1]:.2f}")
        print(f"Minimum cost: {value:.2f} tenge")
    else:
        print("\nNo feasible solution exists!")
        print("Note: x1>=4000 and x2>=2*x1 means x2>=8000, but x1+x2<=5000 is impossible.")


def solve_task_b():
    """Task B: Cloud provider (3 variables) - Simplex Method"""
    print("\n" + "="*80)
    print("TASK B: Cloud Provider Resource Allocation (Simplex Method)")
    print("="*80)
    
    # max 6S + 8M + 10L
    # s.t. 2S + 3M + 5L <= 150
    #      4S + 2M + 5L <= 180
    #      3S + 2M + 4L <= 160
    #      M >= 10
    #      S, M, L >= 0
    
    # Convert M >= 10 to -M <= -10
    c = [6, 8, 10]
    A = [
        [2, 3, 5],
        [4, 2, 5],
        [3, 2, 4],
        [0, -1, 0]
    ]
    b = [150, 180, 160, -10]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt, status = solver.solve(verbose=True)
    
    if status == "Optimal":
        print(f"\nOptimal allocation:")
        print(f"  S (Small instances): {x_opt[0]:.2f}")
        print(f"  M (Medium instances): {x_opt[1]:.2f}")
        print(f"  L (Large instances): {x_opt[2]:.2f}")
        print(f"Maximum profit Z*: {z_opt:.2f}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("LINEAR PROGRAMMING ASSIGNMENT - COMPLETE SOLUTION")
    print("="*80)
    
    # Task A: Graphical Method
    print("\n\n" + "="*80)
    print("TASK A: GRAPHICAL METHOD (2 Variables)")
    print("="*80)
    
    solve_scenario_1()
    solve_scenario_2()
    solve_scenario_3()
    solve_scenario_4()
    solve_scenario_5()
    solve_scenario_6()
    
    # Task B: Simplex Method
    print("\n\n" + "="*80)
    print("TASK B: SIMPLEX METHOD (3 Variables)")
    print("="*80)
    
    solve_task_b()
    
    print("\n\n" + "="*80)
    print("ALL TASKS COMPLETED!")
    print("="*80)