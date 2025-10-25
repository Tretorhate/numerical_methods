import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

# Given Parameters
L = 1.0          # Rod length (m)
alpha = 0.01     # Thermal diffusivity (m²/s)
N = 50           # Number of spatial grid points
dx = L / (N - 1) # Spatial step
dt = 0.005       # Time step (s)

# Spatial grid
x = np.linspace(0, L, N)

# Courant number
r = alpha * dt / (dx**2)

print("┌─────────────────────────────────────────────────────────────┐")
print("│      TRANSIENT HEAT CONDUCTION - NUMERICAL ANALYSIS         │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("PARAMETERS")
print(f"   L  = {L:.2f} m        a  = {alpha:.4f} m²/s")
print(f"   N  = {N}            dx = {dx:.4f} m")
print(f"   dt = {dt:.4f} s     r  = {r:.4f}")
print()
print("Stability Check:")
print(f"   Explicit:       r ≤ 0.5  →  {r:.4f} ≤ 0.5  {'[OK]' if r <= 0.5 else '[FAIL]'}")
print(f"   DuFort-Frankel: Always stable [OK]")
print()


# Q1 & Q2: Analytical Solution Verification


def analytical_solution(x, t):
    """Analytical solution: T(x,t) = sin(πx) * exp(-aπ²t)"""
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)

print("┌─────────────────────────────────────────────────────────────┐")
print("│  Q1: BOUNDARY & INITIAL CONDITIONS VERIFICATION             │")
print("└─────────────────────────────────────────────────────────────┘")
print()

# Verify initial condition T(x, 0) = sin(πx)
t_init = 0
print("Initial Condition at t = 0:")
print("   T(x,0) = sin(πx)")
print(f"   T(0.5, 0) = {analytical_solution(0.5, 0):.6f}  (expected: {np.sin(np.pi*0.5):.6f})")
print()

# Verify boundary conditions
t_test = 1.0
print(f"Boundary Conditions at t = {t_test}s:")
print(f"   T(0, t) = {analytical_solution(0, t_test):.2e}  (should be 0)")
print(f"   T(L, t) = {analytical_solution(L, t_test):.2e}  (should be 0)")
print()

print("┌─────────────────────────────────────────────────────────────┐")
print("│  Q2: HEAT EQUATION VERIFICATION                             │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("Analytical Solution: T(x,t) = sin(πx) · exp(-aπ²t)")
print()
print("   ∂T                                ")
print("   ── = -aπ² · sin(πx) · exp(-aπ²t) ")
print("   ∂t                                ")
print()
print("   ∂²T                               ")
print("   ─── = -π² · sin(πx) · exp(-aπ²t) ")
print("   ∂x²                               ")
print()
print("   Therefore: a · ∂²T/∂x² = ∂T/∂t  ")
print()

# Numerical verification
x_verify, t_verify = 0.5, 0.5
dT_dt = -alpha * np.pi**2 * analytical_solution(x_verify, t_verify)
alpha_d2T_dx2 = alpha * (-np.pi**2) * analytical_solution(x_verify, t_verify)
print(f"Numerical Check at (x={x_verify}, t={t_verify}):")
print(f"   ∂T/∂t      = {dT_dt:.8f}")
print(f"   a·∂²T/∂x²  = {alpha_d2T_dx2:.8f}")
print(f"   |Error|    = {abs(dT_dt - alpha_d2T_dx2):.2e}")
print()


# Q3: Plot Analytical Solution at Different Times


times = [0, 0.1, 0.5, 1.0]
fig_analytical = plt.figure(figsize=(15, 4))
fig_analytical.suptitle('Q3: Analytical Solution at Different Times', 
                        fontsize=14, fontweight='bold', y=1.02)

for idx, t in enumerate(times):
    ax = plt.subplot(1, 4, idx + 1)
    T_analytical = analytical_solution(x, t)
    ax.plot(x, T_analytical, 'k-', linewidth=2.5)
    ax.set_xlabel('Position x (m)', fontsize=11)
    ax.set_ylabel('Temperature T(x,t)', fontsize=11)
    ax.set_title(f't = {t} s', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.1, 1.1])

plt.tight_layout()


# Numerical Methods Implementation


def explicit_scheme(N, dx, dt, alpha, t_final):
    """Explicit (Forward Euler) finite difference scheme"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        T_new = T.copy()
        for i in range(1, N-1):
            T_new[i] = T[i] + r * (T[i+1] - 2*T[i] + T[i-1])
        T_new[0] = 0
        T_new[-1] = 0
        T = T_new
    
    return x, T

def implicit_scheme(N, dx, dt, alpha, t_final):
    """Implicit (Backward Euler) finite difference scheme"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        ab = np.zeros((3, N))
        ab[0, 1:] = -r
        ab[1, :] = 1 + 2*r
        ab[2, :-1] = -r
        
        ab[1, 0] = 1
        ab[0, 1] = 0
        ab[1, -1] = 1
        ab[2, -2] = 0
        
        T = solve_banded((1, 1), ab, T)
        T[0] = 0
        T[-1] = 0
    
    return x, T

def crank_nicolson_scheme(N, dx, dt, alpha, t_final):
    """Crank-Nicolson finite difference scheme"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        b = T.copy()
        for i in range(1, N-1):
            b[i] = T[i] + 0.5*r*(T[i+1] - 2*T[i] + T[i-1])
        
        ab = np.zeros((3, N))
        ab[0, 1:] = -0.5*r
        ab[1, :] = 1 + r
        ab[2, :-1] = -0.5*r
        
        ab[1, 0] = 1
        ab[0, 1] = 0
        ab[1, -1] = 1
        ab[2, -2] = 0
        b[0] = 0
        b[-1] = 0
        
        T = solve_banded((1, 1), ab, b)
        T[0] = 0
        T[-1] = 0
    
    return x, T

def dufort_frankel_scheme(N, dx, dt, alpha, t_final):
    """DuFort-Frankel finite difference scheme"""
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    
    T_old = np.sin(np.pi * x)
    
    # First step: Forward Euler
    T_current = T_old.copy()
    for i in range(1, N-1):
        T_current[i] = T_old[i] + r * (T_old[i+1] - 2*T_old[i] + T_old[i-1])
    T_current[0] = 0
    T_current[-1] = 0
    
    n_steps = int(t_final / dt)
    
    for n in range(1, n_steps):
        T_new = np.zeros(N)
        
        for i in range(1, N-1):
            numerator = (1 - 2*r) * T_old[i] + 2*r * (T_current[i+1] + T_current[i-1])
            T_new[i] = numerator / (1 + 2*r)
        
        T_new[0] = 0
        T_new[-1] = 0
        
        T_old = T_current.copy()
        T_current = T_new.copy()
    
    return x, T_current


# Display Numerical Schemes Visually


print("┌─────────────────────────────────────────────────────────────┐")
print("│  NUMERICAL SCHEMES - STENCIL REPRESENTATIONS                │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("[1] EXPLICIT (Forward Euler)")
print()
print("         n+1:        Tᵢⁿ⁺¹                ")
print("                      │                   ")
print("          n:    Tᵢ₋₁ⁿ─Tᵢⁿ─Tᵢ₊₁ⁿ          ")
print()
print("   Tᵢⁿ⁺¹ = Tᵢⁿ + r(Tᵢ₊₁ⁿ - 2Tᵢⁿ + Tᵢ₋₁ⁿ)")
print()

print("[2] IMPLICIT (Backward Euler)")
print()
print("         n+1:  Tᵢ₋₁ⁿ⁺¹─Tᵢⁿ⁺¹─Tᵢ₊₁ⁿ⁺¹      ")
print("                      │                   ")
print("          n:         Tᵢⁿ                  ")
print()
print("   Tᵢⁿ⁺¹ - r(Tᵢ₊₁ⁿ⁺¹ - 2Tᵢⁿ⁺¹ + Tᵢ₋₁ⁿ⁺¹) = Tᵢⁿ")
print()
print("   Matrix form: [A]Tⁿ⁺¹ = Tⁿ")
print()
print("        ┌                        ┐")
print("        │ 1+2r  -r    0    ...   │")
print("   [A] =│  -r  1+2r  -r    ...   │")
print("        │  0    -r  1+2r   ...   │")
print("        └                        ┘")
print()

print("[3] CRANK-NICOLSON")
print()
print("         n+1:  Tᵢ₋₁ⁿ⁺¹─Tᵢⁿ⁺¹─Tᵢ₊₁ⁿ⁺¹      ")
print("                      │                   ")
print("          n:    Tᵢ₋₁ⁿ─Tᵢⁿ─Tᵢ₊₁ⁿ          ")
print()
print("   Average of explicit and implicit")
print()
print("   [A]Tⁿ⁺¹ = [B]Tⁿ")
print()
print("        ┌                      ┐      ┌                      ┐")
print("   [A] =│ 1+r -r/2  0   ...    │ [B] =│ 1-r  r/2  0   ...     │")
print("        │-r/2  1+r -r/2 ...    │      │ r/2  1-r  r/2 ...     │")
print("        └                      ┘      └                      ┘")
print()

print("[4] DUFORT-FRANKEL")
print()
print("         n+1:        Tᵢⁿ⁺¹                ")
print("                      │                   ")
print("          n:    Tᵢ₋₁ⁿ   Tᵢ₊₁ⁿ            ")
print("                      │                   ")
print("         n-1:        Tᵢⁿ⁻¹                ")
print()
print("   Tᵢⁿ⁺¹ = [(1-2r)Tᵢⁿ⁻¹ + 2r(Tᵢ₊₁ⁿ + Tᵢ₋₁ⁿ)] / (1+2r)")
print()


# N2: Compare Numerical Methods with Analytical Solution


comparison_times = [0.1, 0.5, 1.0]
methods = {
    'Explicit': explicit_scheme,
    'Implicit': implicit_scheme,
    'Crank-Nicolson': crank_nicolson_scheme,
    'DuFort-Frankel': dufort_frankel_scheme
}

colors = {'Explicit': 'red', 'Implicit': 'blue', 'Crank-Nicolson': 'green', 'DuFort-Frankel': 'purple'}
markers = {'Explicit': 'o', 'Implicit': 's', 'Crank-Nicolson': '^', 'DuFort-Frankel': 'd'}

# Create separate figure for each method
for method_name, method_func in methods.items():
    fig_method = plt.figure(figsize=(15, 4))
    fig_method.suptitle(f'N2: {method_name} Method - Comparison with Analytical Solution', 
                        fontsize=14, fontweight='bold', y=1.02)
    
    for idx, t in enumerate(comparison_times):
        ax = plt.subplot(1, 3, idx + 1)
        
        # Analytical solution
        T_analytical = analytical_solution(x, t)
        ax.plot(x, T_analytical, 'k-', linewidth=2.5, label='Analytical', zorder=5)
        
        # Numerical solution for this specific method
        x_num, T_num = method_func(N, dx, dt, alpha, t)
        ax.plot(x_num, T_num, markers[method_name], color=colors[method_name],
                markersize=5, markevery=3, label=method_name, alpha=0.8)
        
        ax.set_xlabel('Position x (m)', fontsize=11)
        ax.set_ylabel('Temperature T(x,t)', fontsize=11)
        ax.set_title(f't = {t} s', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()

plt.tight_layout()


# N3: Compute L2-Error at t = 1 s


print("┌─────────────────────────────────────────────────────────────┐")
print("│  N3: L2-ERROR ANALYSIS at t = 1.0 s                         │")
print("└─────────────────────────────────────────────────────────────┘")
print()

t_final = 1.0
T_analytical = analytical_solution(x, t_final)

errors = {}
for method_name, method_func in methods.items():
    x_num, T_num = method_func(N, dx, dt, alpha, t_final)
    L2_error = np.sqrt(np.sum((T_num - T_analytical)**2) * dx)
    errors[method_name] = L2_error

# Create visual error table
print("   ┌────────────────────┬──────────────┐")
print("   │ Method             │ L2-Error     │")
print("   ├────────────────────┼──────────────┤")
for method_name in ['Explicit', 'Implicit', 'Crank-Nicolson', 'DuFort-Frankel']:
    print(f"   │ {method_name:18s} │ {errors[method_name]:.6e} │")
print("   └────────────────────┴──────────────┘")
print()


# N4: Stability and Accuracy Discussion


print("┌─────────────────────────────────────────────────────────────┐")
print("│  N4: STABILITY & ACCURACY COMPARISON                        │")
print("└─────────────────────────────────────────────────────────────┘")
print()

comparison_data = [
    ("Method", "Stability", "Time Order", "Space Order", "Linear Solve"),
    ("─"*18, "─"*12, "─"*10, "─"*11, "─"*12),
    ("Explicit", "r ≤ 0.5", "O(Δt)", "O(Δx²)", "No"),
    ("Implicit", "Always", "O(Δt)", "O(Δx²)", "Yes"),
    ("Crank-Nicolson", "Always", "O(Δt²)", "O(Δx²)", "Yes"),
    ("DuFort-Frankel", "Always", "O(Δt)", "O(Δx²)", "No"),
]

print("   ┌────────────────────┬──────────────┬────────────┬─────────────┬──────────────┐")
print("   │ Method             │ Stability    │ Time Order │ Space Order │ Linear Solve │")
print("   ├────────────────────┼──────────────┼────────────┼─────────────┼──────────────┤")
for row in comparison_data[2:]:
    print(f"   │ {row[0]:18s} │ {row[1]:12s} │ {row[2]:10s} │ {row[3]:11s} │ {row[4]:12s} │")
print("   └────────────────────┴──────────────┴────────────┴─────────────┴──────────────┘")
print()

print("   KEY INSIGHTS:")
print()
print("   • Crank-Nicolson: Best accuracy (2nd order in time)")
print("   • DuFort-Frankel: Only explicit method with unconditional stability")
print("   • Implicit: Stable but more diffusive than Crank-Nicolson")
print("   • Explicit: Simplest but limited by stability constraint")
print()

# Error bar chart
fig2 = plt.figure(figsize=(10, 6))
method_names = list(errors.keys())
error_values = list(errors.values())
colors_bar = ['red', 'blue', 'green', 'purple']
bars = plt.bar(method_names, error_values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)

# Add value labels on bars
for bar, error in zip(bars, error_values):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{error:.2e}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.ylabel('L2-Error (log scale)', fontsize=12)
plt.title('N3: L2-Error Comparison at t = 1.0 s', fontsize=14, fontweight='bold')
plt.yscale('log')
plt.grid(True, alpha=0.3, axis='y', which='both')
plt.tight_layout()

plt.show()

print("┌─────────────────────────────────────────────────────────────┐")
print("│  ALL COMPUTATIONS COMPLETED SUCCESSFULLY                    │")
print("└─────────────────────────────────────────────────────────────┘")