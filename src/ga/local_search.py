import numpy as np

#Perform a 2-opt swap by reversing the segment between positions i and k
def two_opt_swap(route, i, k):
    new_route = route.copy()
    new_route[i:k + 1] = route[i:k + 1][::-1]
    return new_route

#Calculate the total distance of a route
def calculate_total_distance(route, distance_matrix):
    total_distance = 0
    for i in range(len(route)):
        from_city = route[i]
        to_city = route[(i + 1) % len(route)]
        total_distance += distance_matrix[from_city][to_city]
    return total_distance

#2-opt local search implementation for  improvement to route
def two_opt_improvement(route, distance_matrix, max_iterations):
   
    improved = True
    best_route = route.copy()
    best_distance = calculate_total_distance(route, distance_matrix)
    iteration = 0
    
    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        
        for i in range(1, len(route) - 2):
            for k in range(i + 1, len(route)):
                #skip if edges are consecutive
                if k - i <= 1:
                    continue
                    
                new_route = two_opt_swap(best_route, i, k)
                new_distance = calculate_total_distance(new_route, distance_matrix)
                
                if new_distance < best_distance:
                    best_route = new_route
                    best_distance = new_distance
                    improved = True
                    break  #start over with the improved route
                    
            if improved:
                break
                
    return best_route, best_distance