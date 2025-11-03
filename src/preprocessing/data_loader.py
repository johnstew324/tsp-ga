import numpy as np

class TSPDataLoader:
    def __init__(self, filename):
        self.filename = filename
        self.dimension = 0
        self.coordinates = {}
        self.distance_matrix = None
        
    #Load TSP data from TSPLIB format file.
    def load_data(self):

        with open(self.filename, 'r') as file:
            reading_nodes = False
            for line in file:
                line = line.strip()
                if line.startswith("DIMENSION"):
                    self.dimension = int(line.split(":")[1])
                elif line.startswith("NODE_COORD_SECTION"):
                    reading_nodes = True
                elif reading_nodes and line != "EOF":
                    node_id, x, y = map(float, line.split())
                    self.coordinates[int(node_id)] = (x, y)
                elif line == "EOF":
                    break
        
        self._compute_distance_matrix()
        return self.distance_matrix
    
    #Compute the distance matrix for the TSP dataset - using Euclidean disntance
    def _compute_distance_matrix(self):

        size = len(self.coordinates)
        self.distance_matrix = np.zeros((size, size))
        
        for i in range(1, size + 1):
            for j in range(1, size + 1):
                if i != j:
                    x1, y1 = self.coordinates[i]
                    x2, y2 = self.coordinates[j]
                    # Euclidean distance
                    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                    self.distance_matrix[i-1][j-1] = distance
        
        return self.distance_matrix

#   Return the coordinates dictionary
    def get_coordinates(self):
        return self.coordinates

#Return the dimension of the problem
    def get_dimension(self):
        return self.dimension