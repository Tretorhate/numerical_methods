import numpy as np

def analytical_solution(x, y):
    return np.sin(np.pi * x) * np.exp(-np.pi * y)

def boundary_conditions(N):
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    u_bottom = np.sin(np.pi * x)
    u_left = np.zeros(len(y))
    dudx_right = -np.pi * np.exp(-np.pi * y)
    dudy_top = -np.pi * np.sin(np.pi * x) * np.exp(-np.pi)
    return u_bottom, u_left, dudx_right, dudy_top

def solve_liebmann(N, tolerance=1e-6, max_iterations=1000):
    h = 1.0 / N
    u = np.zeros((N + 1, N + 1))
    u_bottom, u_left, dudx_right, dudy_top = boundary_conditions(N)
    
    u[0, :] = u_bottom
    u[:, 0] = u_left
    
    max_diff = float('inf')
    iterations = 0
    
    while max_diff > tolerance and iterations < max_iterations:
        max_diff = 0.0
        
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                old_value = u[i, j]
                
                if i == N and j < N:
                    u[i, j] = u[i-1, j] + h * dudy_top[j]
                elif j == N and i < N:
                    u[i, j] = u[i, j-1] + h * dudx_right[i]
                elif i < N and j < N:
                    u[i, j] = 0.25 * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1])
                
                max_diff = max(max_diff, abs(u[i, j] - old_value))
        
        iterations += 1
    
    return u

def compute_errors(u_numerical, N):
    h = 1.0 / N
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    X, Y = np.meshgrid(x, y)
    u_analytical = analytical_solution(X, Y)
    
    error = np.abs(u_numerical - u_analytical)
    
    error_inf = np.max(error)
    error_l2 = np.sqrt(np.sum(error**2) * h**2)
    
    u_max = np.max(np.abs(u_analytical))
    relative_error_inf = error_inf / u_max
    relative_error_l2 = error_l2 / np.sqrt(np.sum(u_analytical**2) * h**2)
    
    return {
        'L_inf_error': error_inf,
        'L2_error': error_l2,
        'relative_L_inf': relative_error_inf,
        'relative_L2': relative_error_l2
    }

def convergence_study():
    N_values = [20, 40, 80, 160]
    results = []
    
    for N in N_values:
        u_numerical = solve_liebmann(N)
        errors = compute_errors(u_numerical, N)
        
        results.append({
            'N': N,
            'h': 1.0 / N,
            'L_inf_error': errors['L_inf_error'],
            'L2_error': errors['L2_error'],
            'relative_L_inf': errors['relative_L_inf'],
            'relative_L2': errors['relative_L2']
        })
    
    convergence_rates = []
    for i in range(1, len(N_values)):
        h1, h2 = results[i-1]['h'], results[i]['h']
        e1, e2 = results[i-1]['L_inf_error'], results[i]['L_inf_error']
        rate = np.log(e1 / e2) / np.log(h1 / h2)
        convergence_rates.append(rate)
    
    return results

if __name__ == "__main__":
    N = 80
    
    u_numerical = solve_liebmann(N, tolerance=1e-6)
    errors = compute_errors(u_numerical, N)
    
    convergence_results = convergence_study()
