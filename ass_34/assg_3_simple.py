import numpy as np
import matplotlib.pyplot as plt

# Graphical method for 2D LP problems
def find_intersection_point(constraint1, constraint2):
    # constraint format: [a, b, sign, rhs]
    a1 = constraint1[0]
    b1 = constraint1[1]
    rhs1 = constraint1[3]
    
    a2 = constraint2[0]
    b2 = constraint2[1]
    rhs2 = constraint2[3]
    
    # solve: a1*x1 + b1*x2 = rhs1 and a2*x1 + b2*x2 = rhs2
    det = a1 * b2 - a2 * b1
    
    if abs(det) < 0.0000001:
        return None
    
    x1 = (rhs1 * b2 - rhs2 * b1) / det
    x2 = (a1 * rhs2 - a2 * rhs1) / det
    
    return (x1, x2)

def check_if_point_ok(point, constraints, bounds):
    x1 = point[0]
    x2 = point[1]
    
    # check bounds first
    if x1 < bounds[0][0]:
        return False
    if x2 < bounds[1][0]:
        return False
    if bounds[0][1] is not None:
        if x1 > bounds[0][1]:
            return False
    if bounds[1][1] is not None:
        if x2 > bounds[1][1]:
            return False
    
    # check all constraints
    for constraint in constraints:
        a = constraint[0]
        b = constraint[1]
        sign = constraint[2]
        rhs = constraint[3]
        
        value = a * x1 + b * x2
        
        if sign == '<=':
            if value > rhs + 0.000001:
                return False
        elif sign == '>=':
            if value < rhs - 0.000001:
                return False
        elif sign == '=':
            if abs(value - rhs) > 0.000001:
                return False
    
    return True

def find_all_vertices(constraints, bounds):
    vertices = []
    num_constraints = len(constraints)
    
    # find intersections between pairs of constraints
    for i in range(num_constraints):
        for j in range(i + 1, num_constraints):
            point = find_intersection_point(constraints[i], constraints[j])
            if point is not None:
                if check_if_point_ok(point, constraints, bounds):
                    vertices.append(point)
    
    # also check intersections with axes
    for constraint in constraints:
        # check x1 axis (x2 = 0)
        if constraint[1] != 0:
            if constraint[0] != 0:
                x1_val = constraint[3] / constraint[0]
                point = (x1_val, 0)
                if check_if_point_ok(point, constraints, bounds):
                    vertices.append(point)
        
        # check x2 axis (x1 = 0)
        if constraint[0] != 0:
            if constraint[1] != 0:
                x2_val = constraint[3] / constraint[1]
                point = (0, x2_val)
                if check_if_point_ok(point, constraints, bounds):
                    vertices.append(point)
    
    # check origin
    origin = (0, 0)
    if check_if_point_ok(origin, constraints, bounds):
        vertices.append(origin)
    
    # remove duplicates by rounding
    unique_vertices = []
    for v in vertices:
        rounded = (round(v[0], 6), round(v[1], 6))
        if rounded not in unique_vertices:
            unique_vertices.append(rounded)
    
    return unique_vertices

def solve_graphical(objective, constraints, bounds, obj_type='max', plot=True):
    # find all vertices
    vertices = find_all_vertices(constraints, bounds)
    
    if len(vertices) == 0:
        return None, None, "No solution"
    
    # calculate objective value for each vertex
    results = []
    for v in vertices:
        obj_val = objective[0] * v[0] + objective[1] * v[1]
        results.append((v, obj_val))
    
    # find best one
    if obj_type == 'max':
        best = results[0]
        best_val = results[0][1]
        for r in results:
            if r[1] > best_val:
                best = r
                best_val = r[1]
    else:  # min
        best = results[0]
        best_val = results[0][1]
        for r in results:
            if r[1] < best_val:
                best = r
                best_val = r[1]
    
    # plot if needed
    if plot:
        plot_solution(objective, constraints, bounds, vertices, best, obj_type)
    
    return best[0], best[1], results

def plot_solution(objective, constraints, bounds, vertices, optimal, obj_type):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # figure out plot range
    x_vals = []
    y_vals = []
    for v in vertices:
        x_vals.append(v[0])
        y_vals.append(v[1])
    
    x_min = min(0, min(x_vals)) - 5
    x_max = max(x_vals) + 5
    y_min = min(0, min(y_vals)) - 5
    y_max = max(y_vals) + 5
    
    # plot constraints
    x = np.linspace(x_min, x_max, 1000)
    for constraint in constraints:
        a = constraint[0]
        b = constraint[1]
        sign = constraint[2]
        rhs = constraint[3]
        
        if b != 0:
            y = (rhs - a * x) / b
            label_text = str(a) + 'x₁ + ' + str(b) + 'x₂ ' + sign + ' ' + str(rhs)
            ax.plot(x, y, label=label_text)
        else:
            # vertical line
            x_val = rhs / a
            label_text = str(a) + 'x₁ ' + sign + ' ' + str(rhs)
            ax.axvline(x=x_val, label=label_text)
    
    # plot bounds
    if bounds[0][0] is not None:
        ax.axvline(x=bounds[0][0], color='gray', linestyle='--', alpha=0.5, label='x₁ ≥ ' + str(bounds[0][0]))
    if bounds[1][0] is not None:
        ax.axhline(y=bounds[1][0], color='gray', linestyle='--', alpha=0.5, label='x₂ ≥ ' + str(bounds[1][0]))
    
    # shade feasible region
    if len(vertices) >= 3:
        # sort vertices for polygon
        center_x = sum([v[0] for v in vertices]) / len(vertices)
        center_y = sum([v[1] for v in vertices]) / len(vertices)
        
        angles = []
        for v in vertices:
            angle = np.arctan2(v[1] - center_y, v[0] - center_x)
            angles.append(angle)
        
        sorted_vertices = [v for _, v in sorted(zip(angles, vertices))]
        poly = plt.Polygon(sorted_vertices, alpha=0.3, color='green', label='Feasible Region')
        ax.add_patch(poly)
    
    # plot all vertices
    for v in vertices:
        ax.plot(v[0], v[1], 'ko', markersize=8)
        label = '(' + str(round(v[0], 1)) + ', ' + str(round(v[1], 1)) + ')'
        ax.annotate(label, v, xytext=(5, 5), textcoords='offset points')
    
    # highlight optimal
    opt_point = optimal[0]
    opt_val = optimal[1]
    ax.plot(opt_point[0], opt_point[1], 'r*', markersize=20, 
            label='Optimal: (' + str(round(opt_point[0], 2)) + ', ' + str(round(opt_point[1], 2)) + '), Z=' + str(round(opt_val, 2)))
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    title = 'Linear Programming: ' + obj_type.upper() + ' z = ' + str(objective[0]) + 'x₁ + ' + str(objective[1]) + 'x₂'
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# Simplex method
def simplex_solve(c, A, b, maximize=True):
    # convert to numpy arrays
    c_orig = np.array(c)
    A_orig = np.array(A)
    b_orig = np.array(b)
    
    m = A_orig.shape[0]  # number of constraints
    n = A_orig.shape[1]  # number of variables
    
    # convert to standard form
    if maximize:
        c_work = -c_orig.copy()
    else:
        c_work = c_orig.copy()
    
    # add slack variables
    A_work = np.zeros((m, n + m))
    for i in range(m):
        for j in range(n):
            A_work[i, j] = A_orig[i, j]
        A_work[i, n + i] = 1  # slack variable
    
    c_extended = np.zeros(n + m)
    for i in range(n):
        c_extended[i] = c_work[i]
    for i in range(m):
        c_extended[n + i] = 0
    
    b_work = b_orig.copy()
    
    # check if we need phase 1
    need_phase1 = False
    for i in range(m):
        if b_work[i] < -0.0000001:
            need_phase1 = True
            break
    
    if need_phase1:
        # fix negative RHS
        for i in range(m):
            if b_work[i] < -0.0000001:
                for j in range(A_work.shape[1]):
                    A_work[i, j] = -A_work[i, j]
                b_work[i] = -b_work[i]
        
        # phase 1: add artificial variables
        num_vars_before_art = A_work.shape[1]
        A_phase1 = np.zeros((m, num_vars_before_art + m))
        for i in range(m):
            for j in range(num_vars_before_art):
                A_phase1[i, j] = A_work[i, j]
            A_phase1[i, num_vars_before_art + i] = 1  # artificial variable
        
        c_phase1 = np.zeros(num_vars_before_art + m)
        for i in range(num_vars_before_art):
            c_phase1[i] = 0
        for i in range(m):
            c_phase1[num_vars_before_art + i] = 1
        
        # initial basis for phase 1
        basis = []
        for i in range(m):
            basis.append(num_vars_before_art + i)
        
        # run phase 1
        basis, status = simplex_iterate(A_phase1, b_work, c_phase1, basis)
        
        if status == "Unbounded":
            return None, None, "Unbounded"
        
        # check if artificial variables are zero
        x_phase1 = compute_solution(A_phase1, basis, b_work)
        art_sum = 0
        for i in range(m):
            art_sum += x_phase1[num_vars_before_art + i]
        
        if art_sum > 0.000001:
            return None, None, "Infeasible"
        
        # remove artificial variables from basis
        new_basis = []
        for b_idx in basis:
            if b_idx < num_vars_before_art:
                new_basis.append(b_idx)
        
        # fill remaining with slack variables
        while len(new_basis) < m:
            for i in range(n, num_vars_before_art):
                if i not in new_basis:
                    new_basis.append(i)
                    break
        
        basis = new_basis
    else:
        # initial basis is slack variables
        basis = []
        for i in range(m):
            basis.append(n + i)
    
    # phase 2 (or regular simplex)
    basis, status = simplex_iterate(A_work, b_work, c_extended, basis)
    
    if status == "Unbounded":
        return None, None, "Unbounded"
    
    # extract solution
    x_full = compute_solution(A_work, basis, b_work)
    x_opt = np.zeros(n)
    for i in range(n):
        x_opt[i] = x_full[i]
    
    z_opt = 0
    for i in range(n):
        z_opt += c_orig[i] * x_opt[i]
    
    return x_opt, z_opt, "Optimal"

def compute_solution(A, basis, b):
    # solve B * x_basis = b
    B = np.zeros((len(basis), len(basis)))
    for i in range(len(basis)):
        for j in range(len(basis)):
            B[i, j] = A[i, basis[j]]
    
    x_basis = np.linalg.solve(B, b)
    
    # build full solution
    x = np.zeros(A.shape[1])
    for i in range(len(basis)):
        x[basis[i]] = x_basis[i]
    
    return x

def simplex_iterate(A, b, c, basis):
    max_iter = 1000  # safety limit
    iter_count = 0
    
    while iter_count < max_iter:
        # compute reduced costs
        reduced_costs = compute_reduced_costs(A, c, basis)
        
        # check if optimal
        is_opt = True
        for i in range(len(reduced_costs)):
            if i not in basis:
                if reduced_costs[i] < -0.0000001:
                    is_opt = False
                    break
        
        if is_opt:
            return basis, "Optimal"
        
        # find entering variable
        entering = None
        best_reduced = 0
        for i in range(A.shape[1]):
            if i not in basis:
                if reduced_costs[i] < -0.0000001:
                    if entering is None or reduced_costs[i] < best_reduced:
                        entering = i
                        best_reduced = reduced_costs[i]
        
        if entering is None:
            return basis, "Optimal"
        
        # compute direction
        B = np.zeros((len(basis), len(basis)))
        for i in range(len(basis)):
            for j in range(len(basis)):
                B[i, j] = A[i, basis[j]]
        
        a_entering = np.zeros(len(basis))
        for i in range(len(basis)):
            a_entering[i] = A[i, entering]
        
        direction = np.linalg.solve(B, a_entering)
        
        # compute current solution
        x_basis = np.linalg.solve(B, b)
        
        # minimum ratio test
        ratios = []
        for i in range(len(x_basis)):
            if direction[i] > 0.0000001:
                ratio = x_basis[i] / direction[i]
                ratios.append((ratio, i))
        
        if len(ratios) == 0:
            return basis, "Unbounded"
        
        # find minimum ratio
        min_ratio = ratios[0][0]
        leaving_idx = ratios[0][1]
        for r in ratios:
            if r[0] < min_ratio:
                min_ratio = r[0]
                leaving_idx = r[1]
        
        # update basis
        basis[leaving_idx] = entering
        iter_count += 1
    
    return basis, "Optimal"  # reached max iterations

def compute_reduced_costs(A, c, basis):
    # solve B^T * y = c_B+
    B = np.zeros((len(basis), len(basis)))
    for i in range(len(basis)):
        for j in range(len(basis)):
            B[i, j] = A[i, basis[j]]
    
    c_b = np.zeros(len(basis))
    for i in range(len(basis)):
        c_b[i] = c[basis[i]]
    
    y = np.linalg.solve(B.T, c_b)
    
    # compute reduced costs: c - A^T * y
    reduced = np.zeros(A.shape[1])
    for j in range(A.shape[1]):
        reduced[j] = c[j]
        for i in range(A.shape[0]):
            reduced[j] -= A[i, j] * y[i]
    
    # set basis reduced costs to 0
    for b_idx in basis:
        reduced[b_idx] = 0.0
    
    return reduced


# Scenario functions
def solve_scenario_1():
    print("\n" + "="*80)
    print("SCENARIO 1: Server Maintenance Tasks")
    print("="*80)
    
    objective = [40, 30]
    constraints = [
        [3, 2, '<=', 120],
        [2, 1, '<=', 70],
        [0, 1, '>=', 10]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'max', True)
    print("\nOptimal solution: A=" + str(round(optimal[0], 2)) + ", B=" + str(round(optimal[1], 2)))
    print("Maximum profit: $" + str(round(value, 2)))
    print("\nAll vertices evaluated:")
    for r in all_results:
        v = r[0]
        obj = r[1]
        print("  (" + str(round(v[0], 2)) + ", " + str(round(v[1], 2)) + ") → Z = " + str(round(obj, 2)))

def solve_scenario_2():
    print("\n" + "="*80)
    print("SCENARIO 2: Software Products")
    print("="*80)
    
    objective = [4, 6]
    constraints = [
        [3, 6, '<=', 36],
        [0, 1, '<=', 8]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'max', True)
    print("\nOptimal solution: x1=" + str(round(optimal[0], 2)) + ", x2=" + str(round(optimal[1], 2)))
    print("Maximum value: " + str(round(value, 2)))

def solve_scenario_3():
    print("\n" + "="*80)
    print("SCENARIO 3: Data Center Resources")
    print("="*80)
    
    objective = [5, 4]
    constraints = [
        [1, -1, '>=', 2],
        [1, 1, '>=', 6]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'max', True)
    print("\nOptimal solution: x1=" + str(round(optimal[0], 2)) + ", x2=" + str(round(optimal[1], 2)))
    print("Maximum profit: " + str(round(value, 2)))

def solve_scenario_4():
    print("\n" + "="*80)
    print("SCENARIO 4: Cafeteria Plans (Minimization)")
    print("="*80)
    
    objective = [1000, 1500]
    constraints = [
        [2000, 1000, '>=', 14000],
        [30, 60, '>=', 480]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'min', True)
    print("\nOptimal solution: x1=" + str(round(optimal[0], 2)) + ", x2=" + str(round(optimal[1], 2)))
    print("Minimum cost: " + str(round(value, 2)) + " tenge")

def solve_scenario_5():
    print("\n" + "="*80)
    print("SCENARIO 5: Student Budget Plan 1")
    print("="*80)
    
    objective = [6, 1]
    constraints = [
        [1, 1, '<=', 12000],
        [1, 0, '>=', 1200],
        [-2, 1, '>=', 0]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'min', True)
    print("\nOptimal solution: x1=" + str(round(optimal[0], 2)) + ", x2=" + str(round(optimal[1], 2)))
    print("Minimum objective: " + str(round(value, 2)))

def solve_scenario_6():
    print("\n" + "="*80)
    print("SCENARIO 6: Student Budget Plan 2")
    print("="*80)
    
    objective = [1, 1]
    constraints = [
        [1, 1, '<=', 5000],
        [1, 0, '>=', 4000],
        [-2, 1, '>=', 0]
    ]
    bounds = [(0, None), (0, None)]
    
    optimal, value, all_results = solve_graphical(objective, constraints, bounds, 'min', True)
    if optimal is not None:
        print("\nOptimal solution: x1=" + str(round(optimal[0], 2)) + ", x2=" + str(round(optimal[1], 2)))
        print("Minimum cost: " + str(round(value, 2)) + " tenge")
    else:
        print("\nNo feasible solution exists!")
        print("Note: x1>=4000 and x2>=2*x1 means x2>=8000, but x1+x2<=5000 is impossible.")

def solve_scenario_1_s():
    print("\n" + "="*60)
    print("SCENARIO 1 (Simplex)")
    print("="*60)
    
    c = [40, 30]
    A = [[3, 2], [2, 1], [0, -1]]
    b = [120, 70, -10]
    
    x_opt, z_opt, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        print("Optimal: A=" + str(round(x_opt[0], 2)) + ", B=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_opt, 2)))
    else:
        print("Status: " + status)

def solve_scenario_2_s():
    print("\n" + "="*60)
    print("SCENARIO 2 (Simplex)")
    print("="*60)
    
    c = [4, 6]
    A = [[3, 6], [0, 1]]
    b = [36, 8]
    
    x_opt, z_opt, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        print("Optimal: x1=" + str(round(x_opt[0], 2)) + ", x2=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_opt, 2)))
    else:
        print("Status: " + status)

def solve_scenario_3_s():
    print("\n" + "="*60)
    print("SCENARIO 3 (Simplex)")
    print("="*60)
    
    c = [5, 4]
    A = [[-1, 1], [-1, -1]]
    b = [-2, -6]
    
    x_opt, z_opt, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        print("Optimal: x1=" + str(round(x_opt[0], 2)) + ", x2=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_opt, 2)))
    else:
        print("Status: " + status)

def solve_scenario_4_s():
    print("\n" + "="*60)
    print("SCENARIO 4 (Simplex)")
    print("="*60)
    
    c = [-1000, -1500]
    A = [[-2000, -1000], [-30, -60]]
    b = [-14000, -480]
    
    x_opt, z_opt_negated, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        z_min = -z_opt_negated
        print("Optimal: x1=" + str(round(x_opt[0], 2)) + ", x2=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_min, 2)))
    else:
        print("Status: " + status)

def solve_scenario_5_s():
    print("\n" + "="*60)
    print("SCENARIO 5 (Simplex)")
    print("="*60)
    
    c = [-6, -1]
    A = [[1, 1], [-1, 0], [2, -1]]
    b = [12000, -1200, 0]
    
    x_opt, z_opt_negated, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        z_min = -z_opt_negated
        print("Optimal: x1=" + str(round(x_opt[0], 2)) + ", x2=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_min, 2)))
    else:
        print("Status: " + status)

def solve_scenario_6_s():
    print("\n" + "="*60)
    print("SCENARIO 6 (Simplex)")
    print("="*60)
    
    c = [-1, -1]
    A = [[1, 1], [-1, 0], [2, -1]]
    b = [5000, -4000, 0]
    
    x_opt, z_opt_negated, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        z_min = -z_opt_negated
        print("Optimal: x1=" + str(round(x_opt[0], 2)) + ", x2=" + str(round(x_opt[1], 2)) + ", Z=" + str(round(z_min, 2)))
    elif status == "Infeasible":
        print("Status: INFEASIBLE")
        print("Proof: x1>=4000 and x2>=2*x1 => x1+x2>=12000, but x1+x2<=5000")
    else:
        print("Status: " + status)

def solve_task_b():
    print("\n" + "="*60)
    print("TASK B: Cloud Provider (Simplex)")
    print("="*60)
    
    c = [6, 8, 10]
    A = [[2, 3, 5], [4, 2, 5], [3, 2, 4], [0, -1, 0]]
    b = [150, 180, 160, -10]
    
    x_opt, z_opt, status = simplex_solve(c, A, b, True)
    
    if status == "Optimal":
        print("Optimal: S=" + str(round(x_opt[0], 2)) + ", M=" + str(round(x_opt[1], 2)) + ", L=" + str(round(x_opt[2], 2)) + ", Z=" + str(round(z_opt, 2)))
    else:
        print("Status: " + status)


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
    # solve_scenario_6_s()
    # solve_task_b()
    
    print("\n" + "="*60)
    print("COMPLETED")
    print("="*60)

