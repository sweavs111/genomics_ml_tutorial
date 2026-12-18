import numpy as np

# a shared function for 
def one_hot_encode(seq):
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    matrix = np.zeros((len(seq), 4))

    # enumerate is needed to get the index from the string
    for index, base in enumerate(seq):
        # check regular base. If not, all zeros stay
        if base in mapping: 
            matrix[index, mapping.get(base)] = 1
    
    return matrix