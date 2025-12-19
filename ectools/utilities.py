import pickle


def pickleload(path):
    """wrap pickle with context manager"""
    with open(path, 'rb') as file:
        loaded = pickle.load(file)
    return loaded


def picklesave(obj, path):
    """wrap pickle with context manager"""
    with open(path, 'wb') as file:
        pickle.dump(obj, file)


def unzip(zipped):
    """inverse operation of zip"""
    return zip(*zipped)


def sort_n(lists, key=None, reverse=False):
    """sort a list of lists by applying `key` to the first list"""
    lists = [list(x) for x in lists]
    if key is None:
        return unzip(sorted(zip(*lists), reverse=reverse))
    else:
        return unzip(sorted(zip(*lists), key=lambda x: key(x[0]), reverse=reverse))


def log2cagr_transf(x, years=5):
    """Takes in log differences, gives CAGR"""
    return (10 ** (x / years)) - 1

def cagr2log_transf(x, years=5):
    return years * np.log10(x + 1)

def make_cagr_diff(years):
    def f(t0,t1):
        return log2cagr_transf(t1-t0,years=years)
    return f