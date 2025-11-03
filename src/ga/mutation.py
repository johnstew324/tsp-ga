import numpy as np

# Swap Mutation
def swap_mutation(route):
    mutated_route = route.copy()
    size = len(route)
    pos1, pos2 = np.random.randint(0, size, 2) # Choose two random positions in the route
    mutated_route[pos1], mutated_route[pos2] = mutated_route[pos2], mutated_route[pos1] # Swap those cities
    
    return mutated_route

# Scramble Mutation
def inversion_mutation(route):
    mutated_route = route.copy()
    size = len(route)
    pos1, pos2 = sorted(np.random.randint(0, size, 2)) # Choose two random positions
    mutated_route[pos1:pos2] = mutated_route[pos1:pos2][::-1] # Reverse the segment between the two positions
    
    return mutated_route

# Scramble Mutation
def scramble_mutation(route):
    mutated_route = route.copy()
    size = len(route)
    pos1, pos2 = sorted(np.random.randint(0, size, 2))
    # Shuffle the cities between the random positions 
    subsequence = mutated_route[pos1:pos2]
    np.random.shuffle(subsequence)
    mutated_route[pos1:pos2] = subsequence
    
    return mutated_route

#  Insertion Mutation
def insertion_mutation(route):
    mutated_route = route.copy()
    size = len(route)
    old_pos, new_pos = np.random.randint(0, size, 2) # Choose two random positions
    city = mutated_route[old_pos] # Store the city to be moved
    
    # Remove the city out of the route and insert it at the new position in the route
    mutated_route = np.delete(mutated_route, old_pos)
    mutated_route = np.insert(mutated_route, new_pos, city)
    
    return mutated_route