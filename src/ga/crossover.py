import numpy as np
from typing import Tuple

#Order Crossover (OX1)
def order_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(np.random.randint(0, size, 2)) #choose random section
    child = np.full(size, -1) #creates an empty child 
    child[start:end] = parent1[start:end]  #Copy section from parent1
    
    # Fill the remaining positions with cities from parent2
    remaining_cities = [city for city in parent2 if city not in child[start:end]]
    
    #fill positions after the section
    j = 0
    for i in range(end, size):
        if child[i] == -1:
            child[i] = remaining_cities[j]
            j += 1
    
    #fill positions before the section
    for i in range(start):
        if child[i] == -1:
            child[i] = remaining_cities[j]
            j += 1
    return child


# Partially Mapped Crossover (PMX)
def partially_mapped_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(np.random.randint(0, size, 2))# Choose random section
    
    child = np.full(size, -1) # create child by selecing matching section from parent1
    child[start:end] = parent1[start:end]
    
    # Create mapping route between parent1 and parent2
    mapping = dict(zip(parent1[start:end], parent2[start:end]))
    reverse_mapping = dict(zip(parent2[start:end], parent1[start:end]))
    
    # Fill in remaining positions based on mapping
    for i in range(size):
        if i < start or i >= end:
            current = parent2[i]
            while current in mapping:
                current = mapping[current]
            child[i] = current
            
    return child


#Cycle Crossover (CX)
def cycle_crossover(parent1, parent2):
    size = len(parent1)
    child = np.full(size, -1)
    
    index = 0 # Start from first city in parent1
    start_value = parent1[0]
    visited = set()  # Keep track of visited cycles of ciies
    
    # swap cycles between parent1 and child
    while index not in visited:
        visited.add(index)
        child[index] = parent1[index]
        value = parent2[index]
        index = np.where(parent1 == value)[0][0]
    
    # fill remaining positions from parent2
    for i in range(size):
        if child[i] == -1:
            child[i] = parent2[i]
            
    return child


#Edge Recombination Crossover (ERX)
def edge_recombination_crossover(parent1, parent2):
    size = len(parent1)
    
    edge_map = {} #creates edge map
    for i in range(size):
        #get neighbouring cities in both parents
        p1_next = parent1[(i + 1) % size]
        p1_prev = parent1[(i - 1) % size]
        p2_next = parent2[(i + 1) % size]
        p2_prev = parent2[(i - 1) % size]
        
        #add the neighbours cites to the edge map
        city = parent1[i]
        edge_map[city] = list(set([p1_next, p1_prev, p2_next, p2_prev]))
    
    #create child starting from first city in parent1
    child = np.full(size, -1)
    current_city = parent1[0]
    child[0] = current_city
    
    #fill in the remaining positions
    for i in range(1, size):
        # remove the current city from all neighbour lists
        for neighbors in edge_map.values():
            if current_city in neighbors:
                neighbors.remove(current_city)
        
        #choosing the next city
        neighbors = edge_map[current_city]
        if neighbors:
            # Choose neighbouring city with the fewest neighbouring cities left
            next_city = min(neighbors, key=lambda x: len(edge_map[x]))
        else:
            # when there are no neighboirs, choose random unvisited city
            unvisited = [city for city in range(size) if city not in child]
            next_city = np.random.choice(unvisited)
            
        child[i] = next_city
        current_city = next_city
        
    return child