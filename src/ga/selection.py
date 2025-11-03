import numpy as np

# Tournament Selection
def tournament_selection(population, fitness_func, tournament_size):
    # Randomly select tournament_size individuals
    tournament_idx = np.random.choice(len(population), tournament_size, replace=False)
    tournament = [population[i] for i in tournament_idx]
    # Return the best individual 
    return min(tournament, key=fitness_func)

# Roulette Wheel Selection
def roulette_wheel_selection(population, fitness_func):
    fitness_values = [fitness_func(ind) for ind in population]# Calculate fitness for all individuals
    # Since TSP is a minimization problem, transform fitness
    # We use max fitness + 1 - fitness to allow for the smaller distances have to higher probability
    max_fitness = max(fitness_values)
    transformed_fitness = [max_fitness + 1 - fit for fit in fitness_values] 
    # calculate  probabilities
    total_fitness = sum(transformed_fitness)
    probabilities = [fit/total_fitness for fit in transformed_fitness]
    # individual selected based on probabilities
    selected_idx = np.random.choice(len(population), p=probabilities)
    return population[selected_idx]

# elitism selection used to select the best individuals from the population
def elitism_selection(population, fitness_func, num_elites):
    fitness_values = [fitness_func(ind) for ind in population]  # Calculate fitness for all individuals
    # Sort population by fitness
    sorted_indices = np.argsort(fitness_values)  # Lower fitness (distance) is better
    # Select the best num_elites individuals
    elite_indices = sorted_indices[:num_elites]
    return [population[i] for i in elite_indices]