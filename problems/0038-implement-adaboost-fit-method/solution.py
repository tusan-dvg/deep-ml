import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []
    p = 1
    
    
    for count in range(n_clf):
        best_t = 0 
        best_error = 10**4
        for j in range(n_features):
            t_list = np.unique(X.T[j])
            for t in t_list:
                p = 1
                h = [p if x >= t else -p for x in X.T[j]]
                
                error = np.sum((h != y) * w)
            
                
                if error > 0.5:
                    p = -1 
                    error = 1 - error
                    h = np.array(h) * p
                else:
                    p = 1 
                if error < best_error:
                    best_j = j
                    best_p = p
                    best_t = t
                    best_error = error  
                    best_h = h 
        alpha = 1/2 * np.log((1 - best_error) / (best_error + 10 **(-10)))
        w = w * np.exp(-alpha * y * best_h)
        w = w / np.sum(w)    
        clf = {
            'polarity': best_p,
            'threshold': best_t,
            'feature_index': best_j,
            'alpha': alpha
        }
        clfs.append(clf)
                            
    

    return clfs
        