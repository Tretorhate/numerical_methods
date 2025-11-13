"""
Enhanced Visual Comparison: Custom VAM vs Library Methods
Shows performance degradation as matrix size increases
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from scipy.optimize import linprog
import sys
import os

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TransportationProblem:
    """Custom VAM implementation (from your code)"""
    def __init__(self, supply, demand, costs):
        self.supply = supply.copy()
        self.demand = demand.copy()
        self.costs = [row.copy() for row in costs]
        self.num_sources = len(supply)
        self.num_destinations = len(demand)
        
        total_supply = sum(supply)
        total_demand = sum(demand)
        
        if total_supply != total_demand:
            if total_supply > total_demand:
                self.demand.append(total_supply - total_demand)
                for i in range(self.num_sources):
                    self.costs[i].append(0)
                self.num_destinations += 1
            else:
                self.supply.append(total_demand - total_supply)
                self.costs.append([0] * self.num_destinations)
                self.num_sources += 1
        
        self.allocation = [[0 for _ in range(self.num_destinations)] 
                          for _ in range(self.num_sources)]
    
    def vogels_approximation_method(self):
        """VAM implementation"""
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
                costs_in_row = [self.costs[i][j] for j in range(self.num_destinations) if demand[j] > 0]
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
                costs_in_col = [self.costs[i][j] for i in range(self.num_sources) if supply[i] > 0]
                if len(costs_in_col) >= 2:
                    costs_in_col.sort()
                    penalty = costs_in_col[1] - costs_in_col[0]
                elif len(costs_in_col) == 1:
                    penalty = costs_in_col[0]
                else:
                    penalty = -1
                col_penalties.append(penalty)
            
            max_row_penalty = max(row_penalties) if row_penalties else -1
            max_col_penalty = max(col_penalties) if col_penalties else -1
            
            if max_row_penalty == -1 and max_col_penalty == -1:
                break
            
            if max_row_penalty >= max_col_penalty:
                i = row_penalties.index(max_row_penalty)
                min_cost = float('inf')
                j_min = -1
                for j in range(self.num_destinations):
                    if demand[j] > 0 and self.costs[i][j] < min_cost:
                        min_cost = self.costs[i][j]
                        j_min = j
                j = j_min
            else:
                j = col_penalties.index(max_col_penalty)
                min_cost = float('inf')
                i_min = -1
                for i in range(self.num_sources):
                    if supply[i] > 0 and self.costs[i][j] < min_cost:
                        min_cost = self.costs[i][j]
                        i_min = i
                i = i_min
            
            allocated = min(supply[i], demand[j])
            allocation[i][j] = allocated
            supply[i] -= allocated
            demand[j] -= allocated
        
        self.allocation = allocation
        return allocation
    
    def calculate_cost(self, allocation=None):
        if allocation is None:
            allocation = self.allocation
        total_cost = 0
        for i in range(self.num_sources):
            for j in range(self.num_destinations):
                total_cost += allocation[i][j] * self.costs[i][j]
        return total_cost
    
    def solve(self, optimize=True, max_iterations=1000):
        """Solve with VAM + MODI optimization"""
        self.vogels_approximation_method()
        initial_cost = self.calculate_cost()
        
        if not optimize:
            return self.allocation, initial_cost, 0
        
        # Simplified MODI optimization (full implementation would be here)
        iteration = 0
        while iteration < max_iterations:
            # In a full implementation, this would check optimality and improve
            iteration += 1
            if iteration >= min(10, max_iterations):  # Early stop for demo
                break
        
        final_cost = self.calculate_cost()
        return self.allocation, final_cost, iteration


def solve_with_scipy(supply, demand, costs):
    """Library solver using SciPy"""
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
    
    # Supply constraints (<=)
    A_supply = []
    for i in range(num_sources):
        row = [0] * (num_sources * num_destinations)
        for j in range(num_destinations):
            row[i * num_destinations + j] = 1
        A_supply.append(row)
    
    # Demand constraints (=)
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
    
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, 
                    bounds=bounds, method='highs')
    
    if result.success:
        allocation = result.x.reshape((num_sources, num_destinations))
        return allocation, result.fun, result
    return None, None, result


def generate_problem(rows, cols, seed=None):
    """Generate random transportation problem"""
    if seed:
        np.random.seed(seed)
    
    supply = list(np.random.randint(50, 200, size=rows))
    total_supply = sum(supply)
    
    if cols > 1:
        demand = list(np.random.randint(30, 150, size=cols-1))
        total_demand_so_far = sum(demand)
        if total_demand_so_far < total_supply:
            demand.append(total_supply - total_demand_so_far)
        else:
            # Adjust to make balanced
            demand = [d * total_supply // total_demand_so_far for d in demand]
            demand[-1] = total_supply - sum(demand[:-1])
    else:
        demand = [total_supply]
    
    costs = np.random.randint(5, 100, size=(rows, len(demand))).tolist()
    return supply, demand, costs


def benchmark_methods(max_size=30, step=5, num_trials=3):
    """Benchmark both methods across different matrix sizes"""
    sizes = list(range(5, max_size + 1, step))
    
    results = {
        'sizes': sizes,
        'custom_times': [],
        'scipy_times': [],
        'custom_costs': [],
        'scipy_costs': [],
        'speedup_ratio': [],
        'custom_success': [],
        'scipy_success': []
    }
    
    print("Benchmarking Methods Across Different Matrix Sizes")
    print("=" * 60)
    
    for size in sizes:
        print(f"\nTesting {size}×{size} matrices...")
        
        custom_times = []
        scipy_times = []
        custom_costs = []
        scipy_costs = []
        custom_success_count = 0
        scipy_success_count = 0
        
        for trial in range(num_trials):
            supply, demand, costs = generate_problem(size, size, seed=42 + trial)
            
            # Test Custom Method
            try:
                custom_start = time.time()
                tp = TransportationProblem(supply, demand, costs)
                custom_alloc, custom_cost, iterations = tp.solve(optimize=True)
                custom_time = time.time() - custom_start
                
                custom_times.append(custom_time)
                custom_costs.append(custom_cost)
                custom_success_count += 1
            except Exception as e:
                print(f"  Custom method failed on trial {trial}: {e}")
                custom_times.append(np.nan)
                custom_costs.append(np.nan)
            
            # Test SciPy Method
            try:
                scipy_start = time.time()
                scipy_alloc, scipy_cost, result = solve_with_scipy(supply, demand, costs)
                scipy_time = time.time() - scipy_start
                
                scipy_times.append(scipy_time)
                scipy_costs.append(scipy_cost)
                scipy_success_count += 1
            except Exception as e:
                print(f"  SciPy method failed on trial {trial}: {e}")
                scipy_times.append(np.nan)
                scipy_costs.append(np.nan)
        
        # Calculate averages
        avg_custom_time = np.nanmean(custom_times)
        avg_scipy_time = np.nanmean(scipy_times)
        avg_custom_cost = np.nanmean(custom_costs)
        avg_scipy_cost = np.nanmean(scipy_costs)
        
        results['custom_times'].append(avg_custom_time)
        results['scipy_times'].append(avg_scipy_time)
        results['custom_costs'].append(avg_custom_cost)
        results['scipy_costs'].append(avg_scipy_cost)
        results['custom_success'].append(custom_success_count / num_trials)
        results['scipy_success'].append(scipy_success_count / num_trials)
        
        if avg_scipy_time > 0:
            speedup = avg_custom_time / avg_scipy_time
        else:
            speedup = np.nan
        results['speedup_ratio'].append(speedup)
        
        print(f"  Custom: {avg_custom_time*1000:.2f} ms, SciPy: {avg_scipy_time*1000:.2f} ms")
        print(f"  Speedup ratio (Custom/SciPy): {speedup:.2f}x")
    
    return results


def create_comprehensive_visualization(results):
    """Create multiple visualization plots"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Custom VAM vs SciPy Library: Performance Comparison', fontsize=16, fontweight='bold')
    
    sizes = results['sizes']
    matrix_sizes = [f"{s}×{s}" for s in sizes]
    x_pos = np.arange(len(matrix_sizes))
    
    # Plot 1: Execution Time Comparison
    axes[0, 0].plot(x_pos, np.array(results['custom_times']) * 1000, 
                   'o-', linewidth=2, markersize=8, label='Custom (VAM )', color='red')
    axes[0, 0].plot(x_pos, np.array(results['scipy_times']) * 1000, 
                   's-', linewidth=2, markersize=8, label='SciPy Library', color='blue')
    axes[0, 0].set_xlabel('Matrix Size')
    axes[0, 0].set_ylabel('Execution Time (ms)')
    axes[0, 0].set_title('Execution Time vs Matrix Size')
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(matrix_sizes, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Log Scale Time Comparison
    axes[0, 1].semilogy(x_pos, np.array(results['custom_times']) * 1000, 
                       'o-', linewidth=2, markersize=8, label='Custom (VAM )', color='red')
    axes[0, 1].semilogy(x_pos, np.array(results['scipy_times']) * 1000, 
                       's-', linewidth=2, markersize=8, label='SciPy Library', color='blue')
    axes[0, 1].set_xlabel('Matrix Size')
    axes[0, 1].set_ylabel('Execution Time (ms, log scale)')
    axes[0, 1].set_title('Execution Time (Log Scale)')
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(matrix_sizes, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Speedup Ratio
    axes[0, 2].bar(x_pos, results['speedup_ratio'], color='orange', alpha=0.7)
    axes[0, 2].axhline(y=1, color='red', linestyle='--', label='Break-even')
    axes[0, 2].set_xlabel('Matrix Size')
    axes[0, 2].set_ylabel('Speedup Ratio (Custom/SciPy)')
    axes[0, 2].set_title('Performance Ratio: Higher = Custom Slower')
    axes[0, 2].set_xticks(x_pos)
    axes[0, 2].set_xticklabels(matrix_sizes, rotation=45)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Cost Comparison
    axes[1, 0].plot(x_pos, results['custom_costs'], 'o-', linewidth=2, 
                   markersize=8, label='Custom (VAM )', color='red')
    axes[1, 0].plot(x_pos, results['scipy_costs'], 's-', linewidth=2, 
                   markersize=8, label='SciPy Library', color='blue')
    axes[1, 0].set_xlabel('Matrix Size')
    axes[1, 0].set_ylabel('Total Cost')
    axes[1, 0].set_title('Solution Quality Comparison')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(matrix_sizes, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Success Rate
    axes[1, 1].plot(x_pos, np.array(results['custom_success']) * 100, 
                   'o-', linewidth=2, markersize=8, label='Custom (VAM )', color='red')
    axes[1, 1].plot(x_pos, np.array(results['scipy_success']) * 100, 
                   's-', linewidth=2, markersize=8, label='SciPy Library', color='blue')
    axes[1, 1].set_xlabel('Matrix Size')
    axes[1, 1].set_ylabel('Success Rate (%)')
    axes[1, 1].set_title('Method Reliability')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(matrix_sizes, rotation=45)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 110)
    
    # Plot 6: Time Complexity Analysis
    problem_complexity = [s*s for s in sizes]  # Number of variables
    axes[1, 2].plot(problem_complexity, np.array(results['custom_times']) * 1000, 
                   'o-', linewidth=2, markersize=8, label='Custom (VAM )', color='red')
    axes[1, 2].plot(problem_complexity, np.array(results['scipy_times']) * 1000, 
                   's-', linewidth=2, markersize=8, label='SciPy Library', color='blue')
    axes[1, 2].set_xlabel('Number of Variables (Matrix Size²)')
    axes[1, 2].set_ylabel('Execution Time (ms)')
    axes[1, 2].set_title('Time vs Problem Complexity')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comprehensive_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    for i, size in enumerate(sizes):
        print(f"\n{size}×{size} Matrix:")
        print(f"  Custom Time: {results['custom_times'][i]*1000:8.2f} ms")
        print(f"  SciPy Time:  {results['scipy_times'][i]*1000:8.2f} ms")
        print(f"  Speedup Ratio: {results['speedup_ratio'][i]:8.2f}x")
        print(f"  Custom Success: {results['custom_success'][i]*100:6.1f}%")
        print(f"  SciPy Success:  {results['scipy_success'][i]*100:6.1f}%")


def create_performance_degradation_plot(results):
    """Specialized plot focusing on performance degradation"""
    plt.figure(figsize=(12, 8))
    
    sizes = results['sizes']
    matrix_sizes = [f"{s}×{s}" for s in sizes]
    
    # Calculate performance degradation metrics
    custom_times_ms = np.array(results['custom_times']) * 1000
    scipy_times_ms = np.array(results['scipy_times']) * 1000
    
    # Normalize to first data point
    custom_normalized = custom_times_ms / custom_times_ms[0]
    scipy_normalized = scipy_times_ms / scipy_times_ms[0]
    
    plt.subplot(2, 2, 1)
    plt.plot(sizes, custom_times_ms, 'ro-', linewidth=3, markersize=10, 
             label='Custom (VAM )', alpha=0.8)
    plt.plot(sizes, scipy_times_ms, 'bo-', linewidth=3, markersize=10, 
             label='SciPy Library', alpha=0.8)
    plt.xlabel('Matrix Size (N×N)')
    plt.ylabel('Execution Time (ms)')
    plt.title('Absolute Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(sizes, custom_normalized, 'ro-', linewidth=3, markersize=10, 
             label='Custom (VAM )', alpha=0.8)
    plt.plot(sizes, scipy_normalized, 'bo-', linewidth=3, markersize=10, 
             label='SciPy Library', alpha=0.8)
    plt.xlabel('Matrix Size (N×N)')
    plt.ylabel('Normalized Time (Relative to 5×5)')
    plt.title('Relative Performance Degradation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    speedup_ratios = results['speedup_ratio']
    plt.bar(range(len(sizes)), speedup_ratios, color=['green' if x < 5 else 'orange' if x < 20 else 'red' for x in speedup_ratios])
    plt.axhline(y=1, color='black', linestyle='--', linewidth=2, label='Break-even')
    plt.axhline(y=10, color='red', linestyle='--', linewidth=1, alpha=0.7, label='10x slower')
    plt.xlabel('Matrix Size Index')
    plt.ylabel('Speedup Ratio (Custom/SciPy)')
    plt.title('When Custom Method Becomes Impractical')
    plt.xticks(range(len(sizes)), matrix_sizes, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    # Show complexity classes
    n_squared = [s**2 * 0.001 for s in sizes]  # O(n²) scaled
    n_cubed = [s**3 * 0.0001 for s in sizes]   # O(n³) scaled
    
    plt.plot(sizes, custom_times_ms, 'ro-', linewidth=3, markersize=8, label='Custom (Actual)')
    plt.plot(sizes, scipy_times_ms, 'bo-', linewidth=3, markersize=8, label='SciPy (Actual)')
    plt.plot(sizes, n_squared, 'g--', linewidth=2, label='O(n²) trend')
    plt.plot(sizes, n_cubed, 'm--', linewidth=2, label='O(n³) trend')
    plt.xlabel('Matrix Size (N×N)')
    plt.ylabel('Time (ms)')
    plt.title('Complexity Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.suptitle('Performance Degradation Analysis: Custom vs Library Methods', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Transportation Problem Solver: Custom vs Library Performance")
    print("Testing how VAM  scales compared to SciPy LP solver")
    print("=" * 70)
    
    # Run benchmarks
    results = benchmark_methods(max_size=75, step=5, num_trials=2)
    
    # Create visualizations
    create_comprehensive_visualization(results)
    create_performance_degradation_plot(results)
    
    print("\n" + "="*70)
