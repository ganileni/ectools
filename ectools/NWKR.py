from numba import jit
import numpy as np
import numbers
from ectools.parallelization import parallel_wrapper
from scipy.stats import norm

GAUSSIAN_KERNEL_NORMALIZATION=1/np.sqrt(2*np.pi)

@jit(nopython=True)
def norm_kernel(distances):
    """gaussian kernel"""
    # no gamma because bandwidth is calculated elsewhere
    return GAUSSIAN_KERNEL_NORMALIZATION * np.exp((-((distances) ** 2))/2)


# list of kernels
_kernel_list = {
    'norm': norm_kernel
}


@jit(nopython=True)
def _predict(X, X_t, y_t, bw, kernel, kill_zero_dist=False):
    """helper function for NWKR. It is fully compiled in Numba, and it vectorizes all that is vectorizable to improve speed.

    Args:
        X: the observations to predict from
        X_t: training dataset observations
        y_t: training dataset predictions
        bw: bandwidth(s) - will perform broadcasting
        kernel: a callable that evaluates kernel densities from euclidean distances

    Returns:
        prediction_out: predictions for observations X
        std_out: standard deviations on predictions for observations X
    """
    # initialize arrays for output
    prediction_out = np.empty(X.shape[0])
    std_out = np.empty(X.shape[0])
    # iterate over each row (observation requiring prediction)
    for k in range(X.shape[0]):
        # normal NWKR algorithm
        distances = np.sqrt((((X_t - X[k, :])/bw) ** 2).sum(axis=1))
        if kill_zero_dist:
            zerodist = distances==0. # can't do np.isclose, numba does not support it (yet)
            distances[zerodist] = np.inf
        weights = kernel(distances)
        weights = weights / np.sum(weights)
        prediction_out[k] = np.sum(weights * y_t)
        # also rescale  dividing by N, following eq 13 of:
        # Angelini, Orazio, and Tiziana Di Matteo. "Complexity of products: the effect of data regularisation." Entropy 20.11 (2018): 814.
        std_out[k] = ((np.sum(weights * (y_t ** 2)) - prediction_out[k] ** 2) ** .5 ) / X_t.shape[0]
    return prediction_out, std_out


@jit(nopython=True)
def _predict_ndim(X, X_t, y_t, bw, kernel, kill_zero_dist=False):
    """helper function for NWKR. It is fully compiled in Numba, and it vectorizes all that is vectorizable to improve speed.

    Args:
        X: the observations to predict from
        X_t: training dataset observations
        y_t: training dataset predictions - MUST be of order 2
        bw: bandwidth(s) - will perform broadcasting
        kernel: a callable that evaluates kernel densities from euclidean distances
        kill_zero_dist: remove the point(s) with zero distance from the data used to do the prediction - useful for when predicting on training data

    Returns:
        prediction_out: predictions for observations X
        std_out: standard deviations on predictions for observations X
    """
    # initialize arrays for output
    prediction_out = np.empty((X.shape[0],y_t.shape[1]))
    std_out = np.empty((X.shape[0],y_t.shape[1]))
    vect_spread = np.empty(X.shape[0])
    # iterate over each row (observation requiring prediction)
    for k in range(X.shape[0]):
        # normal NWKR algorithm
        distances = np.sqrt((((X_t - X[k, :]) / bw) ** 2).sum(axis=1))
        if kill_zero_dist:
            zerodist = distances==0. # can't do np.isclose, numba does not support it (yet)
            distances[zerodist] = np.inf
        weights = kernel(distances)
        weights = weights / np.sum(weights)  # normalize
        prediction_out[k] = weights.dot(y_t) #broadcasts to rows-times-columns product
        # this will be std along all each axis
        # also rescale  dividing by N, following eq 13 of:
        # Angelini, Orazio, and Tiziana Di Matteo. "Complexity of products: the effect of data regularisation." Entropy 20.11 (2018): 814.
        std_out[k] = ((weights.dot(y_t ** 2) - prediction_out[k]**2 ) ** .5 ) / X_t.shape[0]
        # spread of vectors wrt their average
        vect_spread[k] =  np.sqrt((weights.dot(((y_t - prediction_out[k])**2).sum(axis=1))))
    return prediction_out, std_out, vect_spread

class NWKRNoDataError(Exception):
    pass

class NWKR():
    """Nadaraya-Watson kernel regression in the style of Scikit-learn.

    The difference with scikit-learn's is that it supports NaN values both in the fit() and predict() methods: it will output np.nan accordingly. Another difference is that it automatically computes the standard deviations of the estimated prediction distribution. See
        Nadaraya, E. A. (1964). On Estimating Regression. Theory of Probability & Its Applications, 9(1), 141–142. https://doi.org/10.1137/1109020
        Watson, G. S. (1964). Smooth Regression Analysis. Sankhyā: The Indian Journal of Statistics, Series A (1961-2002), 26(4), 359–372. https://doi.org/10.2307/25049340
    for the definition of NWKR and
        Angelini, O., & Di Matteo, T. (2018). Complexity of products: the effect of data regularisation. Retrieved from http://arxiv.org/abs/1808.08249
    for the standard deviations calculation.
    Optimized for speed with Numba.

    Args:
        kernel: must be a string with the name of one of the included kernels (see NWKR._kernel_list) or callable.
        bandwidth: the bandwidth that scale distances in the euclidean space of observations. must be single float or iterable of floats of order 1 (i.e. a vector, for different bandwidths along different dimensions).
        njobs: number of CPU cores to use for computation. njobs>1 requires joblib.
    """

    def __init__(self, kernel='norm', bandwidth=1, njobs=1):
        # bandwidth can also be a np.array, with multiple bw for each dimension
        self.bw = bandwidth
        self.njobs = njobs
        if isinstance(self.bw, list):
            self.bw = np.array(self.bw)
        # if it's a number or a 1-d numpy array:
        if (isinstance(self.bw, numbers.Number)
                or (isinstance(self.bw, np.ndarray) and self.bw.size == 1)):
            self.multiple_bw = False
            if isinstance(bandwidth, np.ndarray):
                # if it's 1-d numpy array, turn into a float
                self.bw = float(self.bw[0])
            else:
                self.bw=float(self.bw)
        else:
            self.multiple_bw = True
            # turn into np.array, needed later for broadcasting
            self.bw = np.array(self.bw)
        if kernel in _kernel_list:
            self.kernel = _kernel_list[kernel]
        else:
            if hasattr(kernel,'__call__'):
                self.kernel = kernel
            else:
                raise TypeError('kernel must be callable or one of included kernels (check NWKR._kernel_list)')

    def fit(self, X, y):
        """Fit using observations X and outcomes y.

        Args:
            X: a np.ndarray of floats of dimension 2
            y: a np.ndarray of floats with the same number of elements as the rows of X

        Returns:
            None

        """
        assert X.ndim == 2 , 'X.ndim != 2, ie X is not of order 2.' # TODO -- should raise ValueError
        assert y.ndim in (1,2) , 'y.ndim must be either 1 or 2, ie X is not of order 1 or 2.' # TODO -- should raise ValueError
        if not X.shape[0] == y.shape[0]:
            raise ValueError('X.shape[0] != y.size, ie X and y have different lengths. X.shape={}, y.shape={}'.format(X.shape,y.shape)) # TODO -- should raise ValueError
        if self.multiple_bw:
            # check that bandwidth has same no. of elements as no. of features in X
            assert len(self.bw.shape) == 1 and self.bw.size == X.shape[1] # TODO -- add assert statement about error
        # only keep complete samples
        keep = np.invert(np.isnan(X).sum(axis=1) > 0)
        if y.ndim == 1:
            keep = keep & np.isfinite(y)
        else:
            keep = keep & np.invert(np.isnan(y).sum(axis=1) > 0)
        if not keep.sum()>0:
            raise NWKRNoDataError('No data available for the model!')
        self.X_t = X[keep]
        self.y_t = y[keep]
        self.n = self.X_t.shape[0]

    def predict(self, X, kill_zero_dist=False):
        """Predict outcomes from observations X, and also calculate standard deviations for the predictions.

        Args:
            X: a np.ndarray of floats, of order 2 (i.e. a matrix).
            kill_zero_dist: remove the point(s) with zero distance from the data used to do the prediction - useful for when predicting on training data. Disabled by default because it requires a bit more computation.

        Returns:
            predictions: a np.ndarray with a prediction for each row in X
            predictions_std: standard deviations on the predictions
        """
        assert X.ndim == 2, 'X.ndim != 2, ie X is not of order 2.' # TODO -- should raise ValueError
        if not X.shape[1] == self.X_t.shape[1]:
            raise ValueError('The X you input in the fit() method has a different number of features than the X you input in the predict() method. X_fit.shape={}, X_predict.shape={}'.format(self.X_t.shape,X.shape)) # TODO -- should raise ValueError
        if self.y_t.ndim == 1:
            predict_fcn = _predict
        else:
            predict_fcn = _predict_ndim

        if self.njobs == 1:
            if self.y_t.ndim == 1:
                predictions, stds = predict_fcn(X, self.X_t, self.y_t, self.bw, self.kernel, kill_zero_dist)
            else:
                predictions, stds, vec_spread = predict_fcn(X, self.X_t, self.y_t, self.bw, self.kernel, kill_zero_dist)
        else:  # parallelize
            def parallel_helper(X):
                return predict_fcn(X, self.X_t, self.y_t, self.bw, self.kernel)

            result = parallel_wrapper(fcn=parallel_helper,
                                      iterable=np.array_split(X, self.njobs, axis=0),
                                      n_jobs=self.njobs, progress=False)
            if self.y_t.ndim == 1:
                predictions, stds = zip(*result)
            else:
                predictions, stds, vec_spread = zip(*result)
            predictions = np.hstack(predictions)
            stds = np.hstack(stds)

        if self.y_t.ndim == 1:
            return predictions, stds
        else:
            return predictions, stds, vec_spread

