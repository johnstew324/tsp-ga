import numpy as np
import time
from .selection import (tournament_selection, roulette_wheel_selection, elitism_selection)
from .crossover import (order_crossover, partially_mapped_crossover, cycle_crossover, edge_recombination_crossover)
from .mutation import (swap_mutation, inversion_mutation, scramble_mutation, insertion_mutation)

#i nitialise the Genetic Algorithm 
class GeneticAlgorithm:
    def __init__(self,
                 distance_matrix,
                 population_size =  100,
                 elite_size  = 10,
                 tournament_size  = 5,
                 mutation_rate  = 0.01,
                 crossover_rate  = 0.7,
                 selection_method  = 'tournament',
                 crossover_method  = 'OX',
                 mutation_method  = 'swap'):
        
        self.distance_matrix = distance_matrix
        self.num_cities = len(distance_matrix)
        self.population_size = population_size
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        
        # Set selection methods
        self.selection_methods = {
            'tournament': self._tournament_selection,
            'roulette': self._roulette_selection,
            #'rank': self._rank_selection 
        }
        self.selection_method = self.selection_methods.get(selection_method)
        if not self.selection_method:
            raise ValueError(f"Invalid selection method: {selection_method}")
        
        # Set crossover methods
        self.crossover_methods = {
            'OX': order_crossover,
            'PMX': partially_mapped_crossover,
            'CX': cycle_crossover,
            'ERX': edge_recombination_crossover
        }
        self.crossover_method = self.crossover_methods.get(crossover_method)
        if not self.crossover_method:
            raise ValueError(f"Invalid crossover method: {crossover_method}")
        
        # Set mutation methods
        self.mutation_methods = {
            'swap': swap_mutation,
            'inversion': inversion_mutation,
            'scramble': scramble_mutation,
            'insertion': insertion_mutation
        }
        self.mutation_method = self.mutation_methods.get(mutation_method)
        if not self.mutation_method:
            raise ValueError(f"Invalid mutation method: {mutation_method}")
        
        # Initialize statistics tracking
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_solution = None
        self.best_fitness = float('inf')
        
        # create initial randomy generated population
    def initialize_population(self):
        return [np.random.permutation(self.num_cities) 
                for _ in range(self.population_size)]
    
    # calculate the total fitness of route
    def calculate_fitness(self, route):
        total_distance = 0
        for i in range(self.num_cities):
            from_city = route[i]
            to_city = route[(i + 1) % self.num_cities]
            total_distance += self.distance_matrix[from_city][to_city]
        return total_distance
    
    # tournament selection method
    def _tournament_selection(self, population):
        return tournament_selection(population, self.calculate_fitness, 
                                  self.tournament_size)
    # roulette wheel selection method
    def _roulette_selection(self, population):
        return roulette_wheel_selection(population, self.calculate_fitness)
    
    ## removed method (never gonna be the best parameter for selection)
    #def _rank_selection(self, population):
    #    return rank_selection(population, self.calculate_fitness)
    
    # run the main genetic algorithm loop
    def evolve(self, generations = 1000):
        start_time = time.time()
        
        #initialise population
        population = self.initialize_population()
        
        for gen in range(generations):
            #calculate fitness for each individuals
            fitness_scores = [self.calculate_fitness(ind) for ind in population]
            
            # update the best and average fitness
            gen_best_fitness = min(fitness_scores)
            gen_avg_fitness = sum(fitness_scores) / len(fitness_scores)
            
            self.best_fitness_history.append(gen_best_fitness)
            self.avg_fitness_history.append(gen_avg_fitness)
            
            # update the best solution
            if gen_best_fitness < self.best_fitness:
                self.best_fitness = gen_best_fitness
                self.best_solution = population[fitness_scores.index(gen_best_fitness)]
            
            #select elite individuals
            elites = elitism_selection(population, self.calculate_fitness, 
                                     self.elite_size)
            
            #create new pop 
            new_population = elites.copy()
            
            # fill in the  rest of the population with children
            while len(new_population) < self.population_size:
                if np.random.random() < self.crossover_rate:
                    # Select parents and create child
                    parent1 = self.selection_method(population)
                    parent2 = self.selection_method(population)
                    child = self.crossover_method(parent1, parent2)
                    
                    # Apply mutation
                    if np.random.random() < self.mutation_rate:
                        child = self.mutation_method(child)
                        
                    new_population.append(child)
                else:
                    # select individuals without crossover
                    new_population.append(self.selection_method(population))
            
            population = new_population
        
        execution_time = time.time() - start_time
        
        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'best_fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'execution_time': execution_time
        }
    # return the best solution and fitness
    def get_best_solution(self):
        return self.best_solution, self.best_fitness