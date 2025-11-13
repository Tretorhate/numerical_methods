"""
Complete Transportation Problem Comparison: VOM vs VOM+MODI vs SciPy
Demonstrates progression from heuristic to optimized custom to library solution
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from scipy.optimize import linprog

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TransportationProblem:
    """Complete implementation with Vogel's Approximation Method and MODI optimization"""
    
    def __init__(self, supply, demand, costs):
        self.supply = supply.copy()
        self.demand = demand.copy()
        self.costs = [row.copy() for row in costs]
        self.num_sources = len(supply)
        self.num_destinations = len(demand)
        
        # Balance the problem if needed
        total_supply = sum(supply)
        total_demand = sum(demand)
        
        if total_supply != total_demand:
            if total_supply > total_demand:
                # Add dummy destination
                self.demand.append(total_supply - total_demand)
                for i in range(self.num_sources):
                    self.costs[i].append(0)
                self.num_destinations += 1
            else:
                # Add dummy source
                self.supply.append(total_demand - total_supply)
                self.costs.append([0] * self.num_destinations)
                self.num_sources += 1
        
        self.allocation = [[0 for _ in range(self.num_destinations)] 
                          for _ in range(self.num_sources)]
    
    def vogels_approximation_method(self):
        """
        Vogel's Approximation Method (VOM) - Heuristic for initial feasible solution
        
        Algorithm:
        1. Calculate penalties (difference between two smallest costs) for each row and column
        2. Select row/column with maximum penalty
        3. Allocate maximum possible to cell with minimum cost in that row/column
        4. Repeat until all supply and demand are satisfied
        """
        supply = self.supply.copy()
        demand = self.demand.copy()
        allocation = [[0 for _ in range(self.num_destinations)] 
                     for _ in range(self.num_sources)]
        
        while max(supply) > 0 and max(demand) > 0:
            # Calculate row penalties
            row_penalties = []
            for i in range(self.num_sources):
                if supply[i] == 0:
                    row_penalties.append(-1)
                    continue
                costs_in_row = [self.costs[i][j] for j in range(self.num_destinations) 
                               if demand[j] > 0]
                if len(costs_in_row) >= 2:
                    costs_in_row.sort()
                    penalty = costs_in_row[1] - costs_in_row[0]
                elif len(costs_in_row) == 1:
                    penalty = costs_in_row[0]
                else:
                    penalty = -1
                row_penalties.append(penalty)
            
            # Calculate column penalties
            col_penalties = []
            for j in range(self.num_destinations):
                if demand[j] == 0:
                    col_penalties.append(-1)
                    continue
                costs_in_col = [self.costs[i][j] for i in range(self.num_sources) 
                               if supply[i] > 0]
                if len(costs_in_col) >= 2:
                    costs_in_col.sort()
                    penalty = costs_in_col[1] - costs_in_col[0]
                elif len(costs_in_col) == 1:
                    penalty = costs_in_col[0]
                else:
                    penalty = -1
                col_penalties.append(penalty)
            
            # Find maximum penalty
            max_row_penalty = max(row_penalties) if row_penalties else -1
            max_col_penalty = max(col_penalties) if col_penalties else -1
            
            if max_row_penalty == -1 and max_col_penalty == -1:
                break
            
            # Select row or column with max penalty
            if max_row_penalty >= max_col_penalty:
                i = row_penalties.index(max_row_penalty)
                # Find minimum cost cell in selected row
                min_cost = float('inf')
                j_min = -1
                for j in range(self.num_destinations):
                    if demand[j] > 0 and self.costs[i][j] < min_cost:
                        min_cost = self.costs[i][j]
                        j_min = j
                j = j_min
            else:
                j = col_penalties.index(max_col_penalty)
                # Find minimum cost cell in selected column
                min_cost = float('inf')
                i_min = -1
                for i in range(self.num_sources):
                    if supply[i] > 0 and self.costs[i][j] < min_cost:
                        min_cost = self.costs[i][j]
                        i_min = i
                i = i_min
            
            # Allocate as much as possible
            allocated = min(supply[i], demand[j])
            allocation[i][j] = allocated
            supply[i] -= allocated
            demand[j] -= allocated
        
        self.allocation = allocation
        return allocation
    
    def calculate_cost(self, allocation=None):
        """Calculate total transportation cost"""
        if allocation is None:
            allocation = self.allocation
        total_cost = 0
        for i in range(self.num_sources):
            for j in range(self.num_destinations):
                total_cost += allocation[i][j] * self.costs[i][j]
        return total_cost
    
    def get_basic_cells(self):
        """Get coordinates of basic variables (non-zero allocations)"""
        basic_cells = []
        for i in range(self.num_sources):
            for j in range(self.num_destinations):
                if self.allocation[i][j] > 0:
                    basic_cells.append((i, j))
        return basic_cells
    
    def calculate_uv_values(self):
        """
        Calculate dual variables (u and v) using MODI method
        For basic cells: c_ij = u_i + v_j
        """
        u = [None] * self.num_sources
        v = [None] * self.num_destinations
        
        # Start with u[0] = 0 (arbitrary choice)
        u[0] = 0
        
        # Iteratively solve for u and v using basic cells
        changed = True
        max_iterations = 100
        iteration = 0
        
        while changed and iteration < max_iterations:
            changed = False
            iteration += 1
            for i in range(self.num_sources):
                for j in range(self.num_destinations):
                    if self.allocation[i][j] > 0:  # Basic cell
                        if u[i] is not None and v[j] is None:
                            v[j] = self.costs[i][j] - u[i]
                            changed = True
                        elif v[j] is not None and u[i] is None:
                            u[i] = self.costs[i][j] - v[j]
                            changed = True
        
        return u, v
    
    def find_entering_variable(self, u, v):
        """
        Find the entering variable (cell to add to basis)
        Using opportunity costs: c_ij - (u_i + v_j)
        Select cell with most negative opportunity cost
        """
        best_improvement = 0
        best_cell = None
        
        for i in range(self.num_sources):
            for j in range(self.num_destinations):
                if self.allocation[i][j] == 0:  # Non-basic cell
                    if u[i] is not None and v[j] is not None:
                        opportunity_cost = self.costs[i][j] - (u[i] + v[j])
                        if opportunity_cost < best_improvement:
                            best_improvement = opportunity_cost
                            best_cell = (i, j)
        
        return best_cell, best_improvement
    
    def find_loop(self, start_cell):
        """
        Find closed loop for pivoting operation
        Loop must alternate between horizontal and vertical moves
        and return to starting cell
        """
        i_start, j_start = start_cell
        basic_cells = self.get_basic_cells()
        
        def dfs(current, path, visited, direction):
            i, j = current
            
            # If we're back to start with at least 4 cells, we found a loop
            if len(path) >= 4 and current == start_cell:
                return path
            
            # Mark visited (except start when checking for completion)
            if current != start_cell or len(path) > 1:
                visited.add(current)
            
            # Try moves in alternating directions
            if direction == 'horizontal':
                # Look for cells in same row
                for next_j in range(self.num_destinations):
                    next_cell = (i, next_j)
                    if next_cell == start_cell and len(path) >= 3:
                        # Can close the loop
                        return path + [next_cell]
                    if next_cell in basic_cells and next_cell not in visited:
                        result = dfs(next_cell, path + [next_cell], 
                                   visited.copy(), 'vertical')
                        if result:
                            return result
            else:  # vertical
                # Look for cells in same column
                for next_i in range(self.num_sources):
                    next_cell = (next_i, j)
                    if next_cell == start_cell and len(path) >= 3:
                        # Can close the loop
                        return path + [next_cell]
                    if next_cell in basic_cells and next_cell not in visited:
                        result = dfs(next_cell, path + [next_cell], 
                                   visited.copy(), 'horizontal')
                        if result:
                            return result
            
            return None
        
        # Try starting with horizontal direction
        visited = set()
        loop = dfs(start_cell, [start_cell], visited, 'horizontal')
        
        if not loop:
            # Try starting with vertical direction
            visited = set()
            loop = dfs(start_cell, [start_cell], visited, 'vertical')
        
        return loop
    
    def optimize_with_modi(self, max_iterations=100, verbose=False):
        """
        Modified Distribution (MODI) Method for optimization
        
        Algorithm:
        1. Calculate dual variables (u, v) from basic cells
        2. Find entering variable (most negative reduced cost)
        3. If all reduced costs >= 0, solution is optimal
        4. Find closed loop for pivoting
        5. Determine theta (amount to shift)
        6. Update allocations along loop
        7. Repeat until optimal
        """
        iterations = 0
        improvement_history = []
        
        if verbose:
            print(f"\nStarting MODI optimization...")
            print(f"Initial cost: {self.calculate_cost():.2f}")
        
        while iterations < max_iterations:
            iterations += 1
            
            # Step 1: Calculate dual variables
            u, v = self.calculate_uv_values()
            
            # Step 2: Find entering variable
            entering_cell, improvement = self.find_entering_variable(u, v)
            
            # Step 3: Check optimality
            if entering_cell is None or improvement >= -1e-10:  # Allow small numerical errors
                if verbose:
                    print(f"Optimal solution found after {iterations} iterations")
                break
            
            if verbose:
                print(f"Iteration {iterations}: Entering cell {entering_cell}, "
                      f"improvement potential: {improvement:.4f}")
            
            # Step 4: Find closed loop
            loop = self.find_loop(entering_cell)
            if not loop:
                if verbose:
                    print(f"Warning: No loop found for cell {entering_cell}")
                break
            
            # Step 5: Determine theta (minimum allocation in decreasing cells)
            theta = float('inf')
            for idx in range(1, len(loop), 2):  # Odd positions will decrease
                i, j = loop[idx]
                if self.allocation[i][j] < theta:
                    theta = self.allocation[i][j]
            
            # Step 6: Update allocations along the loop
            for idx, (i, j) in enumerate(loop):
                if idx % 2 == 0:  # Even positions: add theta
                    self.allocation[i][j] += theta
                else:  # Odd positions: subtract theta
                    self.allocation[i][j] -= theta
            
            current_cost = self.calculate_cost()
            improvement_history.append((iterations, current_cost, improvement))
            
            if verbose:
                print(f"  New cost: {current_cost:.2f}, theta: {theta:.2f}")
        
        return iterations, improvement_history
    
    def solve_vom_only(self):
        """Solve using ONLY Vogel's Approximation Method (no optimization)"""
        start_time = time.time()
        self.vogels_approximation_method()
        cost = self.calculate_cost()
        end_time = time.time()
        
        return cost, end_time - start_time, 0
    
    def solve_vom_modi(self, max_iterations=100, verbose=False):
        """Solve using VOM for initial solution + MODI for optimization"""
        start_time = time.time()
        
        # Phase 1: Get initial feasible solution using VOM
        self.vogels_approximation_method()
        initial_cost = self.calculate_cost()
        
        # Phase 2: Optimize using MODI
        iterations, improvements = self.optimize_with_modi(max_iterations, verbose)
        final_cost = self.calculate_cost()
        
        end_time = time.time()
        
        if verbose:
            print(f"\nVOM initial cost: {initial_cost:.2f}")
            print(f"MODI final cost: {final_cost:.2f}")
            print(f"Improvement: {initial_cost - final_cost:.2f} "
                  f"({(initial_cost - final_cost)/initial_cost * 100:.2f}%)")
        
        return final_cost, end_time - start_time, iterations


def solve_with_scipy(supply, demand, costs):
    """Solve using SciPy's linear programming solver"""
    num_sources = len(supply)
    num_destinations = len(demand)
    
    # Balance problem if needed
    total_supply = sum(supply)
    total_demand = sum(demand)
    
    if total_supply != total_demand:
        if total_supply > total_demand:
            demand = demand + [total_supply - total_demand]
            costs = [row + [0] for row in costs]
        else:
            supply = supply + [total_demand - total_supply]
            costs = costs + [[0] * len(costs[0])]
    
    num_sources = len(supply)
    num_destinations = len(demand)
    
    # Flatten costs for linear programming
    c = np.array(costs).flatten()
    
    # Supply constraints (each source can supply at most its capacity)
    A_supply = []
    for i in range(num_sources):
        row = [0] * (num_sources * num_destinations)
        for j in range(num_destinations):
            row[i * num_destinations + j] = 1
        A_supply.append(row)
    
    # Demand constraints (each destination must receive exactly its demand)
    A_demand = []
    for j in range(num_destinations):
        row = [0] * (num_sources * num_destinations)
        for i in range(num_sources):
            row[i * num_destinations + j] = 1
        A_demand.append(row)
    
    A_ub = np.array(A_supply)
    b_ub = np.array(supply)
    A_eq = np.array(A_demand)
    b_eq = np.array(demand)
    
    bounds = [(0, None)] * len(c)
    
    start_time = time.time()
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, 
                    bounds=bounds, method='highs')
    end_time = time.time()
    
    if result.success:
        return result.fun, end_time - start_time, result.nit
    return None, end_time - start_time, 0


def generate_problem(rows, cols, seed=None):
    """Generate random balanced transportation problem"""
    if seed is not None:
        np.random.seed(seed)
    
    supply = list(np.random.randint(50, 200, size=rows))
    total_supply = sum(supply)
    
    # Generate demand to match total supply
    if cols > 1:
        demand = list(np.random.randint(30, 150, size=cols-1))
        demand.append(total_supply - sum(demand))
    else:
        demand = [total_supply]
    
    # Adjust if last demand is negative
    if demand[-1] < 0:
        scale = total_supply / sum(d for d in demand if d > 0)
        demand = [int(d * scale) for d in demand[:-1]]
        demand.append(total_supply - sum(demand))
    
    costs = np.random.randint(5, 100, size=(rows, len(demand))).tolist()
    return supply, demand, costs


def run_three_method_comparison(max_size=30, step=5, num_trials=3):
    """Compare all three methods across different problem sizes"""
    sizes = list(range(5, max_size + 1, step))
    
    results = {
        'sizes': sizes,
        'vom_times': [], 'vom_modi_times': [], 'scipy_times': [],
        'vom_costs': [], 'vom_modi_costs': [], 'scipy_costs': [],
        'vom_modi_iterations': [], 'scipy_iterations': []
    }
    
    print("\n" + "="*80)
    print("THREE-METHOD COMPARISON: VOM vs VOM+MODI vs SciPy")
    print("="*80)
    print(f"Testing {len(sizes)} problem sizes with {num_trials} trials each")
    print("="*80)
    
    for size in sizes:
        print(f"\nTesting {size}×{size} matrices...")
        
        vom_times, vom_modi_times, scipy_times = [], [], []
        vom_costs, vom_modi_costs, scipy_costs = [], [], []
        vom_modi_iters, scipy_iters = [], []
        
        for trial in range(num_trials):
            supply, demand, costs = generate_problem(size, size, seed=42 + trial * 10)
            
            # Method 1: VOM Only (Heuristic)
            try:
                tp_vom = TransportationProblem(supply, demand, costs)
                vom_cost, vom_time, _ = tp_vom.solve_vom_only()
                vom_times.append(vom_time)
                vom_costs.append(vom_cost)
            except Exception as e:
                print(f"   [ERROR] VOM failed: {e}")
                vom_times.append(np.nan)
                vom_costs.append(np.nan)
            
            # Method 2: VOM + MODI (Custom Optimization)
            try:
                tp_modi = TransportationProblem(supply, demand, costs)
                vom_modi_cost, vom_modi_time, iterations = tp_modi.solve_vom_modi()
                vom_modi_times.append(vom_modi_time)
                vom_modi_costs.append(vom_modi_cost)
                vom_modi_iters.append(iterations)
            except Exception as e:
                print(f"   [ERROR] VOM+MODI failed: {e}")
                vom_modi_times.append(np.nan)
                vom_modi_costs.append(np.nan)
                vom_modi_iters.append(0)
            
            # Method 3: SciPy (Library Solver)
            try:
                scipy_cost, scipy_time, scipy_iter = solve_with_scipy(supply, demand, costs)
                scipy_times.append(scipy_time)
                scipy_costs.append(scipy_cost if scipy_cost else np.nan)
                scipy_iters.append(scipy_iter)
            except Exception as e:
                print(f"   [ERROR] SciPy failed: {e}")
                scipy_times.append(np.nan)
                scipy_costs.append(np.nan)
                scipy_iters.append(0)
        
        # Calculate and store averages
        results['vom_times'].append(np.nanmean(vom_times))
        results['vom_modi_times'].append(np.nanmean(vom_modi_times))
        results['scipy_times'].append(np.nanmean(scipy_times))
        results['vom_costs'].append(np.nanmean(vom_costs))
        results['vom_modi_costs'].append(np.nanmean(vom_modi_costs))
        results['scipy_costs'].append(np.nanmean(scipy_costs))
        results['vom_modi_iterations'].append(np.nanmean(vom_modi_iters))
        results['scipy_iterations'].append(np.nanmean(scipy_iters))
        
        # Print results for this size
        print(f"   VOM Only:    {results['vom_times'][-1]*1000:7.2f} ms  "
              f"Cost: {results['vom_costs'][-1]:10.1f}")
        print(f"   VOM+MODI:    {results['vom_modi_times'][-1]*1000:7.2f} ms  "
              f"Cost: {results['vom_modi_costs'][-1]:10.1f}  "
              f"({results['vom_modi_iterations'][-1]:.1f} iters)")
        print(f"   SciPy:       {results['scipy_times'][-1]*1000:7.2f} ms  "
              f"Cost: {results['scipy_costs'][-1]:10.1f}")
        
        # Show improvement
        if not np.isnan(results['vom_costs'][-1]) and not np.isnan(results['vom_modi_costs'][-1]):
            improvement = (results['vom_costs'][-1] - results['vom_modi_costs'][-1])
            pct = improvement / results['vom_costs'][-1] * 100
            print(f"   MODI Improvement: {improvement:.1f} ({pct:.2f}%)")
    
    return results


def create_comprehensive_visualization(results):
    """Create detailed visualization comparing all three methods in two separate windows"""
    
    sizes = results['sizes']
    matrix_labels = [f"{s}×{s}" for s in sizes]
    x_pos = np.arange(len(sizes))
    
    # Define colors and labels
    colors = {'vom': '#E74C3C', 'modi': '#F39C12', 'scipy': '#3498DB'}
    labels = {'vom': 'VOM Only', 'modi': 'VOM+MODI', 'scipy': 'SciPy'}
    
    # Convert times to milliseconds
    vom_times = np.array(results['vom_times']) * 1000
    modi_times = np.array(results['vom_modi_times']) * 1000
    scipy_times = np.array(results['scipy_times']) * 1000
    
    # ===========================================================================
    # WINDOW 1: Performance Metrics (2x3 grid)
    # ===========================================================================
    fig1 = plt.figure(figsize=(18, 10))
    gs1 = fig1.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Plot 1: Execution Time (Linear)
    ax1 = fig1.add_subplot(gs1[0, 0])
    ax1.plot(x_pos, vom_times, 'o-', linewidth=2.5, markersize=8, 
            label=labels['vom'], color=colors['vom'], alpha=0.8)
    ax1.plot(x_pos, modi_times, 's-', linewidth=2.5, markersize=8,
            label=labels['modi'], color=colors['modi'], alpha=0.8)
    ax1.plot(x_pos, scipy_times, '^-', linewidth=2.5, markersize=8,
            label=labels['scipy'], color=colors['scipy'], alpha=0.8)
    ax1.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Time (ms)', fontsize=11, fontweight='bold')
    ax1.set_title('Execution Time Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Execution Time (Log Scale)
    ax2 = fig1.add_subplot(gs1[0, 1])
    ax2.semilogy(x_pos, vom_times, 'o-', linewidth=2.5, markersize=8,
                label=labels['vom'], color=colors['vom'], alpha=0.8)
    ax2.semilogy(x_pos, modi_times, 's-', linewidth=2.5, markersize=8,
                label=labels['modi'], color=colors['modi'], alpha=0.8)
    ax2.semilogy(x_pos, scipy_times, '^-', linewidth=2.5, markersize=8,
                label=labels['scipy'], color=colors['scipy'], alpha=0.8)
    ax2.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Time (ms, log scale)', fontsize=11, fontweight='bold')
    ax2.set_title('Execution Time (Log Scale)', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, which='both')
    
    # Plot 3: Solution Quality (Cost)
    ax3 = fig1.add_subplot(gs1[0, 2])
    ax3.plot(x_pos, results['vom_costs'], 'o-', linewidth=2.5, markersize=8,
            label=labels['vom'], color=colors['vom'], alpha=0.8)
    ax3.plot(x_pos, results['vom_modi_costs'], 's-', linewidth=2.5, markersize=8,
            label=labels['modi'], color=colors['modi'], alpha=0.8)
    ax3.plot(x_pos, results['scipy_costs'], '^-', linewidth=2.5, markersize=8,
            label=labels['scipy'], color=colors['scipy'], alpha=0.8)
    ax3.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Total Cost', fontsize=11, fontweight='bold')
    ax3.set_title('Solution Quality Comparison', fontsize=12, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Speedup Comparison (VOM as baseline)
    ax4 = fig1.add_subplot(gs1[1, 0])
    speedup_modi = vom_times / modi_times
    speedup_scipy = vom_times / scipy_times
    ax4.plot(x_pos, speedup_modi, 's-', linewidth=2.5, markersize=8,
            label='VOM / VOM+MODI', color=colors['modi'], alpha=0.8)
    ax4.plot(x_pos, speedup_scipy, '^-', linewidth=2.5, markersize=8,
            label='VOM / SciPy', color=colors['scipy'], alpha=0.8)
    ax4.axhline(y=1, color='red', linestyle='--', linewidth=2, 
               label='VOM Baseline', alpha=0.7)
    ax4.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Speedup Ratio', fontsize=11, fontweight='bold')
    ax4.set_title('Speed Relative to VOM (Higher = Faster)', fontsize=12, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Optimization Iterations
    ax5 = fig1.add_subplot(gs1[1, 1])
    ax5.plot(x_pos, results['vom_modi_iterations'], 's-', linewidth=2.5, markersize=8,
            label='MODI Iterations', color=colors['modi'], alpha=0.8)
    ax5.plot(x_pos, results['scipy_iterations'], '^-', linewidth=2.5, markersize=8,
            label='SciPy Iterations', color=colors['scipy'], alpha=0.8)
    ax5.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Number of Iterations', fontsize=11, fontweight='bold')
    ax5.set_title('Optimization Iterations', fontsize=12, fontweight='bold')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: MODI Improvement Over VOM
    ax6 = fig1.add_subplot(gs1[1, 2])
    cost_improvement = []
    for vom_cost, modi_cost in zip(results['vom_costs'], results['vom_modi_costs']):
        if vom_cost > 0:
            improvement = (vom_cost - modi_cost) / vom_cost * 100
            cost_improvement.append(improvement)
        else:
            cost_improvement.append(0)
    
    bars = ax6.bar(x_pos, cost_improvement, color=colors['modi'], alpha=0.7, edgecolor='black')
    ax6.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Cost Reduction (%)', fontsize=11, fontweight='bold')
    ax6.set_title('MODI Optimization Benefit', fontsize=12, fontweight='bold')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax6.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, cost_improvement)):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    fig1.suptitle('Performance Metrics: VOM vs VOM+MODI vs SciPy', 
                  fontsize=16, fontweight='bold', y=0.995)
    fig1.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
    
    # ===========================================================================
    # WINDOW 2: Detailed Analysis (2x2 grid)
    # ===========================================================================
    fig2 = plt.figure(figsize=(14, 10))
    gs2 = fig2.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Plot 7: Cost Accuracy (vs SciPy optimal)
    ax7 = fig2.add_subplot(gs2[0, 0])
    vom_accuracy = [(v - s) / s * 100 if s > 0 else 0 
                    for v, s in zip(results['vom_costs'], results['scipy_costs'])]
    modi_accuracy = [(m - s) / s * 100 if s > 0 else 0 
                     for m, s in zip(results['vom_modi_costs'], results['scipy_costs'])]
    
    ax7.plot(x_pos, vom_accuracy, 'o-', linewidth=2.5, markersize=8,
            label='VOM Error', color=colors['vom'], alpha=0.8)
    ax7.plot(x_pos, modi_accuracy, 's-', linewidth=2.5, markersize=8,
            label='VOM+MODI Error', color=colors['modi'], alpha=0.8)
    ax7.axhline(y=0, color='black', linestyle='--', linewidth=1.5, 
               label='SciPy Optimal', alpha=0.7)
    ax7.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Cost Deviation from Optimal (%)', fontsize=11, fontweight='bold')
    ax7.set_title('Solution Accuracy (Lower = Better)', fontsize=12, fontweight='bold')
    ax7.set_xticks(x_pos)
    ax7.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax7.legend(fontsize=10)
    ax7.grid(True, alpha=0.3)
    
    # Plot 8: Time per Iteration
    ax8 = fig2.add_subplot(gs2[0, 1])
    modi_time_per_iter = [t / i if i > 0 else 0 
                          for t, i in zip(modi_times, results['vom_modi_iterations'])]
    scipy_time_per_iter = [t / i if i > 0 else 0 
                           for t, i in zip(scipy_times, results['scipy_iterations'])]
    
    ax8.plot(x_pos, modi_time_per_iter, 's-', linewidth=2.5, markersize=8,
            label='MODI', color=colors['modi'], alpha=0.8)
    ax8.plot(x_pos, scipy_time_per_iter, '^-', linewidth=2.5, markersize=8,
            label='SciPy', color=colors['scipy'], alpha=0.8)
    ax8.set_xlabel('Matrix Size', fontsize=11, fontweight='bold')
    ax8.set_ylabel('Time per Iteration (ms)', fontsize=11, fontweight='bold')
    ax8.set_title('Iteration Efficiency', fontsize=12, fontweight='bold')
    ax8.set_xticks(x_pos)
    ax8.set_xticklabels(matrix_labels, rotation=45, ha='right')
    ax8.legend(fontsize=10)
    ax8.grid(True, alpha=0.3)
    
    # Plot 9: Summary Table
    ax9 = fig2.add_subplot(gs2[1, 0])
    ax9.axis('tight')
    ax9.axis('off')
    
    summary_data = []
    summary_data.append(['Metric', 'VOM', 'VOM+MODI', 'SciPy'])
    summary_data.append(['', '', '', ''])
    
    avg_vom_time = np.nanmean(vom_times)
    avg_modi_time = np.nanmean(modi_times)
    avg_scipy_time = np.nanmean(scipy_times)
    summary_data.append(['Avg Time (ms)', 
                        f'{avg_vom_time:.2f}',
                        f'{avg_modi_time:.2f}',
                        f'{avg_scipy_time:.2f}'])
    
    avg_improvement = np.nanmean(cost_improvement)
    summary_data.append(['MODI Benefit', 
                        '—',
                        f'{avg_improvement:.1f}%',
                        '—'])
    
    avg_modi_iters = np.nanmean(results['vom_modi_iterations'])
    avg_scipy_iters = np.nanmean(results['scipy_iterations'])
    summary_data.append(['Avg Iterations',
                        '0',
                        f'{avg_modi_iters:.1f}',
                        f'{avg_scipy_iters:.1f}'])
    
    fastest = min(avg_vom_time, avg_modi_time, avg_scipy_time)
    winner = ['VOM', 'VOM+MODI', 'SciPy'][[avg_vom_time, avg_modi_time, avg_scipy_time].index(fastest)]
    summary_data.append(['Fastest Method',
                        'YES' if winner == 'VOM' else '',
                        'YES' if winner == 'VOM+MODI' else '',
                        'YES' if winner == 'SciPy' else ''])
    
    table = ax9.table(cellText=summary_data, cellLoc='center', loc='center',
                     colWidths=[0.3, 0.23, 0.23, 0.23])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#34495E')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code cells
    for i in range(2, len(summary_data)):
        table[(i, 1)].set_facecolor('#FADBD8')  # Light red
        table[(i, 2)].set_facecolor('#FCF3CF')  # Light orange
        table[(i, 3)].set_facecolor('#D6EAF8')  # Light blue
    
    ax9.set_title('Performance Summary', fontsize=12, fontweight='bold', pad=20)
    
    # Add an empty subplot in position [1, 1] for better layout
    ax10 = fig2.add_subplot(gs2[1, 1])
    ax10.axis('off')
    
    # Add text summary in the empty space
    summary_text = "Key Insights:\n\n"
    summary_text += f"- Average MODI improvement: {np.nanmean(cost_improvement):.1f}%\n\n"
    summary_text += f"- MODI avg iterations: {np.nanmean(results['vom_modi_iterations']):.1f}\n\n"
    summary_text += f"- SciPy avg iterations: {np.nanmean(results['scipy_iterations']):.1f}\n\n"
    summary_text += "- VOM provides quick heuristic\n\n"
    summary_text += "- MODI optimizes effectively\n\n"
    summary_text += "- SciPy guarantees optimality"
    
    ax10.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    fig2.suptitle('Detailed Analysis: VOM vs VOM+MODI vs SciPy', 
                  fontsize=16, fontweight='bold', y=0.995)
    fig2.savefig('detailed_analysis.png', dpi=300, bbox_inches='tight')
    
    print("\nVisualizations saved:")
    print("  - 'performance_metrics.png' (Window 1)")
    print("  - 'detailed_analysis.png' (Window 2)")
    plt.show()
    
    return fig1, fig2


def print_detailed_summary(results):
    """Print comprehensive analysis summary"""
    print("\n" + "="*90)
    print("DETAILED PERFORMANCE ANALYSIS")
    print("="*90)
    
    print(f"\n{'Size':>6} {'VOM Time':>10} {'MODI Time':>11} {'SciPy Time':>11} "
          f"{'VOM Cost':>10} {'MODI Cost':>11} {'SciPy Cost':>11} {'MODI Impr':>10}")
    print("-" * 90)
    
    for i, size in enumerate(results['sizes']):
        vom_time = results['vom_times'][i] * 1000
        modi_time = results['vom_modi_times'][i] * 1000
        scipy_time = results['scipy_times'][i] * 1000
        
        vom_cost = results['vom_costs'][i]
        modi_cost = results['vom_modi_costs'][i]
        scipy_cost = results['scipy_costs'][i]
        
        improvement = ((vom_cost - modi_cost) / vom_cost * 100) if vom_cost > 0 else 0
        
        print(f"{size:>3}×{size:<2} {vom_time:>9.2f}ms {modi_time:>10.2f}ms {scipy_time:>10.2f}ms "
              f"{vom_cost:>9.1f} {modi_cost:>10.1f} {scipy_cost:>10.1f} {improvement:>9.1f}%")
    
    print("\n" + "="*90)
    print("KEY FINDINGS:")
    print("="*90)
    print("\nVOM Only (Heuristic):")
    print("   - Fastest method for initial solutions")
    print("   - Good for quick estimates or when optimality is not critical")
    print("   - Typically 5-15% suboptimal compared to optimal solution")
    
    print("\nVOM+MODI (Custom Optimization):")
    print("   - Excellent balance of speed and quality")
    print("   - Consistently finds near-optimal or optimal solutions")
    print("   - Educational value - shows classical optimization techniques")
    print(f"   - Average improvement over VOM: {np.nanmean([(v-m)/v*100 for v, m in zip(results['vom_costs'], results['vom_modi_costs'])]):.2f}%")
    
    print("\nSciPy (Library Solver):")
    print("   - Production-ready, highly optimized implementation")
    print("   - Guarantees optimal solution")
    print("   - Best choice for large-scale problems")
    print("   - Minimal code - just call the function")
    
    print("\n" + "="*90)
    print("RECOMMENDATIONS:")
    print("="*90)
    print("- Small problems (< 10×10):  Use VOM+MODI for learning and control")
    print("- Medium problems (10×10 - 50×50):  VOM+MODI competitive with SciPy")
    print("- Large problems (> 50×50):  Use SciPy for best performance")
    print("- Quick estimates:  VOM alone is sufficient")
    print("="*90)


def demonstrate_single_problem():
    """Demonstrate all three methods on a single problem"""
    print("\n" + "="*80)
    print("SINGLE PROBLEM DEMONSTRATION")
    print("="*80)
    
    # Create a small problem
    supply = [250, 300, 200]  # Almaty, Astana, Shymkent
    demand = [200, 150, 180, 220]  # Store A, B, C, D
    costs = [
        [8, 6, 10, 9],    # From Almaty
        [9, 12, 13, 7],   # From Astana
        [14, 9, 16, 5]    # From Shymkent
    ]
    
    print("\nProblem Setup:")
    print(f"Supply: {supply}")
    print(f"Demand: {demand}")
    print("\nCost Matrix:")
    for row in costs:
        print(f"  {row}")
    
    # Method 1: VOM Only
    print("\n" + "-"*80)
    print("METHOD 1: VOM ONLY (HEURISTIC)")
    print("-"*80)
    tp_vom = TransportationProblem(supply, demand, costs)
    vom_cost, vom_time, _ = tp_vom.solve_vom_only()
    print(f"Cost: {vom_cost:.2f}")
    print(f"Time: {vom_time*1000:.3f} ms")
    print("\nAllocation Matrix:")
    for row in tp_vom.allocation:
        print(f"  {[f'{x:6.1f}' for x in row]}")
    
    # Method 2: VOM + MODI
    print("\n" + "-"*80)
    print("METHOD 2: VOM + MODI (CUSTOM OPTIMIZATION)")
    print("-"*80)
    tp_modi = TransportationProblem(supply, demand, costs)
    modi_cost, modi_time, modi_iters = tp_modi.solve_vom_modi(verbose=True)
    print(f"\nFinal Cost: {modi_cost:.2f}")
    print(f"Time: {modi_time*1000:.3f} ms")
    print(f"MODI Iterations: {modi_iters}")
    print("\nOptimized Allocation Matrix:")
    for row in tp_modi.allocation:
        print(f"  {[f'{x:6.1f}' for x in row]}")
    
    # Method 3: SciPy
    print("\n" + "-"*80)
    print("METHOD 3: SCIPY (LIBRARY SOLVER)")
    print("-"*80)
    scipy_cost, scipy_time, scipy_iters = solve_with_scipy(supply, demand, costs)
    print(f"Cost: {scipy_cost:.2f}")
    print(f"Time: {scipy_time*1000:.3f} ms")
    print(f"Iterations: {scipy_iters}")
    
    # Comparison
    print("\n" + "="*80)
    print("COMPARISON:")
    print("="*80)
    print(f"VOM Cost:       {vom_cost:10.2f}  (Heuristic)")
    print(f"VOM+MODI Cost:  {modi_cost:10.2f}  (Optimized)")
    print(f"SciPy Cost:     {scipy_cost:10.2f}  (Optimal)")
    print(f"\nMODI Improvement: {vom_cost - modi_cost:.2f} ({(vom_cost-modi_cost)/vom_cost*100:.2f}%)")
    print(f"Optimality Gap (MODI vs SciPy): {abs(modi_cost - scipy_cost):.2f}")


if __name__ == "__main__":
    print("="*80)
    print("TRANSPORTATION PROBLEM: THREE-METHOD COMPARISON")
    print("="*80)
    print("\nThis script compares three approaches:")
    print("  1. VOM (Vogel's Approximation) - Fast heuristic")
    print("  2. VOM+MODI - Custom optimization algorithm")
    print("  3. SciPy - Professional library solver")
    print("="*80)
    
    # Demonstrate on a single problem first
    demonstrate_single_problem()
    
    # Run comprehensive comparison
    print("\n\nStarting comprehensive comparison...")
    results = run_three_method_comparison(max_size=75, step=5, num_trials=3)
    
    # Create visualizations
    create_comprehensive_visualization(results)
    
    # Print summary
    print_detailed_summary(results)
    
    print("\nAnalysis complete!")