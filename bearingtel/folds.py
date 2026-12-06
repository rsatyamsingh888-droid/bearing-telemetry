TEST_BEARINGS =  [5, 10, 15, 20]
GROUPS = [[1, 2, 3, 4], [6, 7, 8, 9], [11, 12, 13, 14], [16, 17, 18, 19]]
NUM_FOLDS = 4

def fold_bearings(fold):
    val = [group[fold] for group in GROUPS]
    train = [b for group in GROUPS for b in group if b not in val]
    return train, val

