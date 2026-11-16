import math
from collections import Counter
import numpy as np
def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    _, counts = np.unique(labels, return_counts= True)
    p = counts / len(labels)
    entr = -np.sum(p * np.log2(p))
    return entr
def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    labels = [example[target_attr] for example in examples ] 
    initial_entr = calculate_entropy(labels)
    groups = {}
    for example in examples:
        key = example[attr]
        value = example[target_attr]
        if key not in groups:
            groups[key] = []
        groups[key].append(value)
    weighted_entr = 0.0  
    for char in groups.values():
        weight = len(char) / len(examples)
        weighted_entr += weight * calculate_entropy(char)
    return float(initial_entr - weighted_entr)
    
    

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    clas = [example[target_attr] for example in examples]
    spisok = sorted(Counter(clas), key = lambda x: (-Counter(clas)[x],x))
    return spisok[0]
    

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
   """Build a decision tree using the ID3 algorithm."""
   klas = [example[target_attr] for example in examples]
   if len(Counter(klas)) == 1:
       return klas[0]
   else:
       if attributes == []:
           return majority_class(examples, target_attr)
       else:
            best_attr = attributes[0]
            h = 0 
            for attr in attributes:
                new_h = calculate_information_gain(examples, attr, target_attr)
                if new_h > h:
                    best_attr = attr
                    h = new_h 
            remaining_attr = [ attr for attr in attributes if attr != best_attr]
            groups = {}
            for example in examples:
                keys = example[best_attr]
                if keys not in groups:
                    groups[keys] = []
                groups[keys].append(example)
            
            tree = {best_attr: {}}

            for value in sorted(groups):
                    group_examples = groups[value]
                    subtree = learn_decision_tree(
                    group_examples,
                    remaining_attr,
                    target_attr )
                    tree[best_attr][value] = subtree

            return tree