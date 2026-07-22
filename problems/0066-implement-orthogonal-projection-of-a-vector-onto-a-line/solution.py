def orthogonal_projection(v, L):
    
    chislo = (sum([ v[i] * L[i] for i in range(len(L))])) / (sum([L[i]**2 for i in range(len(L))]))
    result = [ chislo * L[i] for i in range(len(L))]
    return result 
