import numpy as np


def north_west_corner(supply, demand, costs):
    m = len(supply)
    n = len(demand)
    alloc = np.zeros((m, n))
    
    i = 0
    j = 0
    supply = supply.copy()  
    demand = demand.copy()
    
    while i < m and j < n:
        min_val = min(supply[i], demand[j])
        alloc[i][j] = min_val
        supply[i] -= min_val
        demand[j] -= min_val
        
        if supply[i] == 0:
            i += 1
        elif demand[j] == 0:  
            j += 1
    
    total_cost = np.sum(alloc * costs)
    return alloc, total_cost



if __name__ == "__main__":
    # supply = [20, 30]
    # demand = [15, 35]
    # costs = [
    #     [3, 4],
    #     [2, 5]
    # ]
    
    # alloc, total_cost = north_west_corner(supply, demand, costs)
    supply = [150, 175, 275]
    demand = [200, 100, 300]
    costs = [
        [6, 8, 10],
        [7, 11, 11],
        [4, 5, 12]
    ]
    
    alloc, total_cost = north_west_corner(supply, demand, costs)
    
    print("Allocation:")
    print(alloc)
    print(f"\nTotal cost: {total_cost}")
