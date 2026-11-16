
from collections import Counter

def confusion_matrix(data):
    matrix = Counter(map(tuple,data))
    tp = matrix[(1,1)]
    fn = matrix[(1,0)]
    tn = matrix[(0,0)]
    fp = matrix[(0,1)]
    final_matrix = [[tp, fn], [fp, tn]]
    return final_matrix 