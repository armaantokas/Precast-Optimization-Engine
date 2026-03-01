def demould_decision(strength, threshold):
    return strength >= threshold

def confidence_score(predicted, threshold):
    return min(1.0, predicted / threshold)