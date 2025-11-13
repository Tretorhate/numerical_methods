import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import json

class GraphicalLPSolver:
    """Solver for 2-variable LP problems using graphical method"""
    
    def __init__(self, objective, constraints, bounds, obj_type='max'):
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
        
        for i in range(n):
            for j in range(i+1, n):
                vertex = self._intersection(self.constraints[i], self.constraints[j])
                if vertex and self._is_feasible(vertex):
                    vertices.append(vertex)
        
        for constraint in self.constraints:
            if constraint[1] != 0:
                x1 = constraint[3] / constraint[0] if constraint[0] != 0 else 0
                vertex = (x1, 0)
                if self._is_feasible(vertex):
                    vertices.append(vertex)
            if constraint[0] != 0:
                x2 = constraint[3] / constraint[1] if constraint[1] != 0 else 0
                vertex = (0, x2)
                if self._is_feasible(vertex):
                    vertices.append(vertex)
        
        if self._is_feasible((0, 0)):
            vertices.append((0, 0))
        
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
        
        results = []
        for v in vertices:
            obj_value = self.c[0] * v[0] + self.c[1] * v[1]
            results.append((v, obj_value))
        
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
    """Simplex method solver with Two-Phase approach for LP problems"""
    
    def __init__(self, c, A, b, maximize=True):
        self.c_orig = np.array(c)
        self.A_orig = np.array(A)
        self.b = np.array(b)
        self.maximize = maximize
        self.m, self.n = self.A_orig.shape
        
    def solve(self, verbose=False):
        """Solve using simplex method with Two-Phase approach if needed"""
        c, A, b_work = self._prepare_standard_form()
        needs_phase_one = np.any(b_work < -1e-10)
        
        if needs_phase_one:
            basis = self._run_two_phase_simplex(A, b_work, c, verbose)
            if basis is None:
                return None, None, "Infeasible"
        else:
            if verbose:
                print("="*60)
                print("SIMPLEX METHOD")
                print("="*60)
            basis = list(range(self.n, self.n + self.m))
        
        basis, status = self._simplex_iteration(A, b_work, c, basis, verbose, 
                                                "Phase II" if needs_phase_one else "Simplex")
        
        if status == "Unbounded":
            return None, None, "Unbounded"
        
        return self._extract_solution(A, basis, b_work, verbose)
    
    def _prepare_standard_form(self):
        """Convert to standard form: add slack variables, negate objective if needed"""
        c = -self.c_orig if self.maximize else self.c_orig
        A = np.hstack([self.A_orig, np.eye(self.m)])
        c_extended = np.hstack([c, np.zeros(self.m)])
        b_work = self.b.copy()
        return c_extended, A, b_work
    
    def _run_two_phase_simplex(self, A, b_work, c, verbose):
        """Run Phase I to find initial BFS when there are negative RHS values"""
        if verbose:
            print("="*60)
            print("TWO-PHASE SIMPLEX")
            print("="*60)
        
        self._fix_negative_rhs(A, b_work)
        A_phase1, c_phase1, basis = self._setup_phase_one(A)
        basis, status = self._simplex_iteration(A_phase1, b_work, c_phase1, basis, 
                                                verbose, "Phase I")
        
        if status == "Unbounded":
            return None
        
        if not self._check_phase_one_feasibility(A_phase1, basis, b_work, verbose):
            return None
        
        basis = self._prepare_phase_two_basis(basis, A.shape[1])
        
        if verbose:
            print("\nPhase II starting...")
        
        return basis
    
    def _fix_negative_rhs(self, A, b_work):
        """Multiply rows with negative RHS by -1 to make RHS positive"""
        for i in range(self.m):
            if b_work[i] < -1e-10:
                A[i, :] = -A[i, :]
                b_work[i] = -b_work[i]
    
    def _setup_phase_one(self, A):
        """Setup Phase I problem: add artificial variables"""
        A_phase1 = np.hstack([A, np.eye(self.m)])
        c_phase1 = np.hstack([np.zeros(A.shape[1]), np.ones(self.m)])
        basis = list(range(A.shape[1], A.shape[1] + self.m))
        return A_phase1, c_phase1, basis
    
    def _check_phase_one_feasibility(self, A_phase1, basis, b_work, verbose):
        """Check if Phase I found a feasible solution (artificial vars = 0)"""
        x_phase1 = self._compute_full_solution(A_phase1, basis, b_work)
        artificial_sum = np.sum(x_phase1[A_phase1.shape[1] - self.m:])
        
        if artificial_sum > 1e-6:
            return False
        return True
    
    def _prepare_phase_two_basis(self, basis, n_vars_without_artificial):
        """Remove artificial variables from basis and fill with slack variables"""
        basis = [b for b in basis if b < n_vars_without_artificial]
        while len(basis) < self.m:
            for i in range(self.n, n_vars_without_artificial):
                if i not in basis:
                    basis.append(i)
                    break
        return basis
    
    def _compute_full_solution(self, A, basis, b):
        """Compute full solution vector from basis"""
        x = np.zeros(A.shape[1])
        B = A[:, basis]
        x_basis = np.linalg.solve(B, b)
        for i, var in enumerate(basis):
            x[var] = x_basis[i]
        return x
    
    def _extract_solution(self, A, basis, b_work, verbose):
        """Extract final solution and objective value"""
        x = self._compute_full_solution(A, basis, b_work)
        x_opt = x[:self.n]
        z_opt = self.c_orig @ x_opt
        return x_opt, z_opt, "Optimal"
    
    def _simplex_iteration(self, A, b, c, basis, verbose, phase_name):
        """Run simplex iterations until optimal or unbounded"""
        iteration = 0
        
        while True:
            reduced_costs = self._compute_reduced_costs(A, c, basis)
            
            if self._is_optimal(reduced_costs):
                return basis, "Optimal"
            
            entering = self._select_entering_variable(reduced_costs, basis, A.shape[1])
            if entering is None:
                return basis, "Optimal"
            
            B = A[:, basis]
            direction = np.linalg.solve(B, A[:, entering])
            x_basis = np.linalg.solve(B, b)
            
            leaving_idx, ratios = self._minimum_ratio_test(x_basis, direction)
            if leaving_idx is None:
                return basis, "Unbounded"
            
            leaving = basis[leaving_idx]
            basis[leaving_idx] = entering
            iteration += 1
    
    def _compute_reduced_costs(self, A, c, basis):
        """Compute reduced costs: c_bar = c - A^T y where B^T y = c_B"""
        B = A[:, basis]
        y = np.linalg.solve(B.T, c[basis])
        reduced_costs = c - A.T @ y
        reduced_costs[basis] = 0.0
        return reduced_costs
    
    def _is_optimal(self, reduced_costs, tol=1e-10):
        """Check if current solution is optimal (all reduced costs >= 0)"""
        return np.all(reduced_costs >= -tol)
    
    def _select_entering_variable(self, reduced_costs, basis, n_vars):
        """Select entering variable with most negative reduced cost"""
        non_basis_indices = [j for j in range(n_vars) 
                            if j not in basis and reduced_costs[j] < -1e-10]
        if not non_basis_indices:
            return None
        return min(non_basis_indices, key=lambda j: reduced_costs[j])
    
    def _minimum_ratio_test(self, x_basis, direction):
        """Perform minimum ratio test to select leaving variable"""
        ratios = []
        for i in range(len(x_basis)):
            if direction[i] > 1e-10:
                ratios.append((x_basis[i] / direction[i], i))
        
        if not ratios:
            return None, ratios
        
        _, leaving_idx = min(ratios)
        return leaving_idx, ratios
        
    @staticmethod
    def from_json(filename):
        """Load problem from JSON file"""
        with open(filename, 'r') as f:
            data = json.load(f)
        return SimplexSolver(data['c'], data['A'], data['b'], 
                            maximize=data.get('maximize', True))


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


def solve_scenario_1_s():
    """Scenario 1: Simplex method"""
    print("\n" + "="*60)
    print("SCENARIO 1 (Simplex)")
    print("="*60)
    
    c = [40, 30]
    A = [[3, 2], [2, 1], [0, -1]]
    b = [120, 70, -10]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt, status = solver.solve()
    
    if status == "Optimal":
        print(f"Optimal: A={x_opt[0]:.2f}, B={x_opt[1]:.2f}, Z={z_opt:.2f}")
    else:
        print(f"Status: {status}")


def solve_scenario_2_s():
    """Scenario 2: Simplex method"""
    print("\n" + "="*60)
    print("SCENARIO 2 (Simplex)")
    print("="*60)
    
    c = [4, 6]
    A = [[3, 6], [0, 1]]
    b = [36, 8]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt, status = solver.solve()
    
    if status == "Optimal":
        print(f"Optimal: x1={x_opt[0]:.2f}, x2={x_opt[1]:.2f}, Z={z_opt:.2f}")
    else:
        print(f"Status: {status}")


def solve_scenario_3_s():
    """Scenario 3: Simplex method"""
    print("\n" + "="*60)
    print("SCENARIO 3 (Simplex)")
    print("="*60)
    
    c = [5, 4]
    A = [[-1, 1], [-1, -1]]
    b = [-2, -6]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt, status = solver.solve()
    
    if status == "Optimal":
        print(f"Optimal: x1={x_opt[0]:.2f}, x2={x_opt[1]:.2f}, Z={z_opt:.2f}")
    else:
        print(f"Status: {status}")


def solve_scenario_4_s():
    """Scenario 4: Simplex method (minimization)"""
    print("\n" + "="*60)
    print("SCENARIO 4 (Simplex)")
    print("="*60)
    
    c = [-1000, -1500]
    A = [[-2000, -1000], [-30, -60]]
    b = [-14000, -480]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt_negated, status = solver.solve()
    
    if status == "Optimal":
        z_min = -z_opt_negated
        print(f"Optimal: x1={x_opt[0]:.2f}, x2={x_opt[1]:.2f}, Z={z_min:.2f}")
    else:
        print(f"Status: {status}")


def solve_scenario_5_s():
    """Scenario 5: Simplex method (minimization)"""
    print("\n" + "="*60)
    print("SCENARIO 5 (Simplex)")
    print("="*60)

    c = [-6, -1]
    A = [[1, 1], [-1, 0], [2, -1]]
    b = [12000, -1200, 0]

    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt_negated, status = solver.solve()

    if status == "Optimal":
        z_min = -z_opt_negated
        print(f"Optimal: x1={x_opt[0]:.2f}, x2={x_opt[1]:.2f}, Z={z_min:.2f}")
    else:
        print(f"Status: {status}")

def solve_scenario_6_s():
    """Scenario 6: Simplex method (INFEASIBLE)"""
    print("\n" + "="*60)
    print("SCENARIO 6 (Simplex)")
    print("="*60)
    
    c = [-1, -1]
    A = [[1, 1], [-1, 0], [2, -1]]
    b = [5000, -4000, 0]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt_negated, status = solver.solve()
    
    if status == "Optimal":
        z_min = -z_opt_negated
        print(f"Optimal: x1={x_opt[0]:.2f}, x2={x_opt[1]:.2f}, Z={z_min:.2f}")
    elif status == "Infeasible":
        print("Status: INFEASIBLE")
        print("Proof: x1>=4000 and x2>=2*x1 => x1+x2>=12000, but x1+x2<=5000")
    else:
        print(f"Status: {status}")
        
def solve_task_b():
    """Task B: Cloud provider (3 variables)"""
    print("\n" + "="*60)
    print("TASK B: Cloud Provider (Simplex)")
    print("="*60)
    
    c = [6, 8, 10]
    A = [[2, 3, 5], [4, 2, 5], [3, 2, 4], [0, -1, 0]]
    b = [150, 180, 160, -10]
    
    solver = SimplexSolver(c, A, b, maximize=True)
    x_opt, z_opt, status = solver.solve()
    
    if status == "Optimal":
        print(f"Optimal: S={x_opt[0]:.2f}, M={x_opt[1]:.2f}, L={x_opt[2]:.2f}, Z={z_opt:.2f}")
    else:
        print(f"Status: {status}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("LINEAR PROGRAMMING ASSIGNMENT")
    print("="*60)
    
    print("\n" + "="*60)
    print("GRAPHICAL METHOD")
    print("="*60)
    
    # solve_scenario_1()
    # solve_scenario_2()
    # solve_scenario_3()
    # solve_scenario_4()
    # solve_scenario_5()
    solve_scenario_6()
    
    print("\n" + "="*60)
    print("SIMPLEX METHOD")
    print("="*60)
    
    # solve_scenario_1_s()
    # solve_scenario_2_s()
    # solve_scenario_3_s()
    # solve_scenario_4_s()
    # solve_scenario_5_s()
    solve_scenario_6_s()
    # solve_task_b()
    
    print("\n" + "="*60)
    print("COMPLETED")
    print("="*60)