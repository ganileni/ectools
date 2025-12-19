from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from ectools.NWKR import NWKR, NWKRNoDataError
from itertools import combinations
from ectools.utilities import sort_n


# TODO -- implement masks in stack error evaluation

def error_vect(pred, groundtruth):
    return pred - groundtruth
    """error, elementwise"""


def abs_error_vect(pred, groundtruth):
    return np.abs(pred - groundtruth)
    """absolute error, elementwise"""


def mare_error_vect(pred, groundtruth):
    """mean average relative error, elementwise"""
    return np.abs((pred - groundtruth) / groundtruth)


def mae_error(pred, groundtruth):
    """mean average error"""
    return np.nanmean(abs_error_vect(pred, groundtruth))
    


def mse_error(pred, groundtruth):
    """mean root square error"""
    return np.sqrt(np.nanmean(np.power(error_vect(pred, groundtruth), 2)))


def mae_mse_mix(frac):
    assert 0 <= frac <= 1

    def mix(pred, groundtruth):
        return frac * mae_error(pred, groundtruth) + (1 - frac) * mse_error(pred, groundtruth)

    return mix


def mare_error(pred, groundtruth):
    """mean average relative error"""
    return np.nanmean(mare_error_vect(pred, groundtruth))


def msre_error(pred, groundtruth):
    """mean square relative error"""
    return np.sqrt(np.nanmean(np.power(mare_error_vect(pred, groundtruth), 2)))


error_dict = {
    'mae': mae_error,
    'mse': mse_error,
    'mare': mare_error,
    'msre': msre_error,
}

error_dict_vect = {
    'abs': abs_error_vect,
    'err': error_vect,
    'mare': mare_error_vect,
}


class SPSb():
    """This class makes N-dimensional SPSb predictions given observed trajectories and velocities.
       It is basically a wrapper around the NWKR class that manages reshaping data arrays and renormalizing data.

       Arguments:
           trajectories: a list of numpy arrays, one for each indicator used to make a prediction. Each numpy array should be of shape [n_years,n_countries]. They will be used as features by NWKR.
           y_vel: the values to be used as prediction variable y by NWKR. Can be either numpy array or list of numpy arrays (to predict a vector).
           bandwidth: the bandwidth that scale distances in the euclidean space of observations. must be single float or iterable of floats of order 1 (i.e. a vector, for different bandwidths along different dimensions).

       Returns:
           an SPSb object.
       """

    def __init__(self, trajectories, y_vel, bandwidth=.6):
        self.trajectories = trajectories
        self.y_vel = y_vel
        if isinstance(y_vel,np.ndarray):
            self.vector_prediction = False
        elif isinstance(y_vel,list):
            self.vector_prediction = True
        else:
            raise ValueError('y_vel can only be np.ndarray or list.')
        y_data_lengths = [x.shape for x in self.y_vel] if self.vector_prediction else [self.y_vel.shape]
        if not len(set([x.shape for x in self.trajectories] + y_data_lengths)) == 1:
            raise AssertionError('Arrays in `trajectories` or `y_vel` do not all have the same shape!')
        self.bw = bandwidth
        self.model = NWKR(kernel='norm', bandwidth=self.bw)
        # reshape data from wide to long format
        X = np.vstack([x.flatten() for x in self.trajectories]).T
        if self.vector_prediction:
            y = np.vstack([x.flatten() for x in self.y_vel]).T
        else:
            y = self.y_vel.flatten()
        self.model.fit(X, y)

    def predict(self, points, kill_zero_dist = False):
        """Predict using the SPSb model.

        Arguments:
            points: a list of coordinate vectors, one for each prediction to be made. Each coordinate vector must have the same number of elements as there are dimensions in the SPSb model fitted at initialization.
            kill_zero_dist: remove the point(s) with zero distance from the data used to do the prediction - useful for when predicting on training data. Disabled by default because it requires a bit more computation.

        Returns:
            predictions: SPSb predictions
            std: the expected error of the prediction
            vec_spread: [only if model predicts a vector] the expected spread of vectors for the prediction
        """
        assert len(set([(len(x.shape)) for x in points])) == 1 and len(points[0].shape) == 1
        # reshape data from long to wide
        X = np.vstack(points).T
        if self.vector_prediction:
            prediction, std, vec_spread = self.model.predict(X,kill_zero_dist)
        else:
            prediction, std = self.model.predict(X,kill_zero_dist)
        # rescale standard devs
        std = std * np.sqrt(self.model.n)
        if self.vector_prediction:
            return prediction, std, vec_spread
        else:
            return prediction, std

class SPSbResult(SimpleNamespace):
    """
    A class to hold the results of one SPSb computation. The results are accessed as attributes of the object.

    Arguments:
        pred: np.ndarray containing the predictions. Must be of shape [n_years,n_countries] or [n_dimensions,n_years,n_countries] if predicting a vector instead of a scalar.
        groundtruth: np.ndarray containing the ground truth. Must be of shape [n_years,n_countries] or [n_dimensions,n_years,n_countries] if predicting a vector instead of a scalar.
        std: np.ndarray containing the standard deviations (expected errors of prediction). Must be of shape [n_years,n_countries] or [n_dimensions,n_years,n_countries] if predicting a vector instead of a scalar.
        vec_spread: np.ndarray containing the vector spread measure (produced by SPSb when predicting a vector quantity). Must be of shape [n_years,n_countries] or [n_dimensions,n_years,n_countries] if predicting a vector instead of a scalar.        
        train: attribute left to save an SPSbResults object, just a convenience to save train and test results in the same namespace

    Returns:
        self: an SPSbResult object.

    Attributes:
        pred, std, groundtruth: see Arguments.
        errors: a dict containing the prediction errors. Lazily computed on first access.
        delay_y: ground truth delayed by self.dt years. Lazily computed on first access.
    """
    def __init__(self, pred=None, groundtruth=None, std=None, vec_spread=None, train=None):
        super(SPSbResult,self).__init__()
        self.pred = pred
        self.groundtruth = groundtruth
        self.std = std
        self.vec_spread = vec_spread
        if self.pred is not None:
            if self.pred.ndim == 3:
                self.vector_prediction = True
            else:
                self.vector_prediction = False
        else:
            self.vector_prediction = False
        self.train = train

    @property
    def errors(self):
        """Lazily computed delayed model errors"""
        try:
            return self._errors
        except AttributeError:
            self._compute_error()
            return self._errors

    def _compute_error(self):
        self._errors = dict()
        for e in ['mae', 'mse']:
            if self.vector_prediction:
                # axes of the predicted vectors are on the first axis of pred and groundtruth tensors
                self._errors[e] = [error_dict[e](p,g) for p,g in zip(self.pred, self.groundtruth)]
            else:
                self._errors[e] = error_dict[e](self.pred, self.groundtruth)

class BacktestData():
    def __init__(self,data:np.ndarray,split:int,start_period:int = None):
        """Represents an array of data to be used for backtesting, divides it into train and test parts.

        Arguments:
        data: numpy array where the first dimension represents time.
        split: where to split between train data and test data
        start_period: int to indicate where the dataset starts
        """
        assert split < data.shape[0]
        self._data = data
        self._split = split
        self.train = data[:split]
        self.test = data[split:]
        self.train_len = self.train.shape[0]
        self.test_len = self.test.shape[0]
        self.start_period = start_period

    @property
    def time_periods(self):
        if self.start_period is not None:
            return tuple(range(self.start_period,self.start_period+self._data.shape[0]))
        else:
            return tuple(range(self._data.shape[0]))
    
    @property
    def train_periods(self):
        return self.time_periods[:self.train_len]

    @property
    def test_periods(self):
        return self.time_periods[self.train_len:]
    

class BacktestDataTDiff(BacktestData):
    def __init__(self,data:np.ndarray,split:int,dt:int,diff_fcn = lambda t0, t1: t1-t0, start_period:int = None):
        """Represents an array of data to be used for backtesting, divides it into train and test parts, computes time differences.

        Arguments:
        data: numpy array where the first dimension represents time.
        split: where to split between train data and test data
        dt: over how many periods of time to compute the time differences
        dff_fcn: function with signature (t0,t1) that computes time differences
        start_period: int to indicate where the dataset starts
        """

        super(BacktestDataTDiff, self).__init__(data,split,start_period)
        assert data.shape[0] > dt + split
        assert dt
        self.dt = dt
        self._dtm1 = dt-1 # dt minus 1
        self.diff_fcn = diff_fcn
        _d = diff_fcn(data[:-dt],data[dt:]) # compute differences
        self.d_train = _d[:split] # first dimension will be split - dt +1
        self.d_test = _d[split:] # first dimension will be (data.shape[0] - split) - dt +1
        self.test = self.test[:-dt] # remove from (non-differentiated) test data subsequent periods which have no ground truth
        # self.train = self.train[:-dt] # remove from (non-differentiated) train data subsequent periods to avoid information leak in backtesting
        # self.d_train = self.d_train[:-dt]
        self.d_train_len = self.d_train.shape[0]
        self.d_test_len = self.d_test.shape[0]

    def cut_backtest_test_data(self, test_data: np.ndarray):
        """Data from BacktestData objects with same data and `split` will have a `test` attribute that is `BacktestDataTDiff.d_test_len + dt`, this function removes the last `dt` entries."""
        return test_data[:-self.dt]

    def cut_backtest_train_data(self, test_data: np.ndarray):
        """Data from BacktestData objects with same data and `split` will have a `test` attribute that is `BacktestDataTDiff.d_test_len + dt`, this function removes the last `dt-1` entries."""
        if self._dtm1:
            return test_data[:-(self._dtm1)]
        else: # case for dt=1: return whole array
            return test_data

    # shorthand for the cut_backtest_test_data function
    cbd_te = cut_backtest_test_data
    cbd_tr = cut_backtest_train_data

    @property
    def d_time_periods(self):
        return self.time_periods[:-self.dt]

    @property
    def d_train_periods(self):
        return self.train_periods

    @property
    def d_test_periods(self):
        return self.test_periods[:-self.dt]

    @property
    def d_time_periods_ends(self):
        return tuple(x+self.dt for x in self.d_time_periods)

    @property
    def d_train_periods_ends(self):
        return tuple(x+self.dt for x in self.d_train_periods)

    @property
    def d_test_periods_ends(self):
        return tuple(x+self.dt for x in self.d_test_periods)

    @property
    def d_test_periods_tuples(self):
        return tuple(zip(self.d_test_periods,self.d_test_periods_ends))

    @property
    def d_train_periods_tuples(self):
        return tuple(zip(self.d_train_periods,self.d_train_periods_ends))

def dt_characterisation(Y: BacktestDataTDiff):
    training_data = '{}-{}'.format(Y.d_train_periods[0],Y.d_train_periods_ends[-1])
    test_data = '{}-{}'.format(Y.d_test_periods[0],Y.d_test_periods_ends[-1])
    train_periods = ', '.join('{}-{}'.format(x[0],x[1]) for x in Y.d_train_periods_tuples)
    test_periods = ', '.join('{}-{}'.format(x[0],x[1]) for x in Y.d_test_periods_tuples)
    out_str = \
        'dt == {dt}\n' \
        'Training data: {training_data}\n' \
        'Test data: {test_data}\n' \
        'Training periods: {train_periods}\n' \
        'Test periods: {test_periods}\n' \
        .format(dt=Y.dt,training_data=training_data,test_data=test_data,train_periods=train_periods,test_periods=test_periods) 
    return out_str

# class BacktestValidationDataTDiff(BacktestDataTDiff):
#     """Represents an array of data to be used for backtesting, divides it into train and test parts, computes time differences.

#         Arguments:
#         data: numpy array where the first dimension represents time.
#         split: where to split between train data and test data
#         dt: over how many periods of time to compute the time differences
#         dff_fcn: function with signature (t0,t1) that computes time differences
#         start_period: int to indicate where the dataset starts
#         val_split: where to split between train and validation data
#         """
#         def __init__(self,data:np.ndarray,split:int,dt:int,diff_fcn = lambda t0, t1: t1-t0, start_period:int = None):
#             super(BacktestValidationDataTDiff, self).__init__(data,split,dt,diff_fcn,start_period)

        

def dt_predictor_iterator(trajectories: [np.ndarray], y:np.ndarray, dt:int, diff_fcn = lambda t0, t1: t1-t0, start_period:int = None, min_train_len: int = 1):
    """[rewrite] Yields splitted backtest data so that you can backtest the model at a given dt by re-tuning the bandwidth for each year and only making predictions for that year
    first element in the iterator will contain the most test data, last element the least test data."""
    for K,split in enumerate(reversed(range(y.shape[0]-dt))):
        if split < min_train_len:
            break
        cut = None if not K else -K
        slicer = slice(None,cut)
        X = [BacktestData(data=t[slicer],split=split,start_period=start_period) for t in trajectories]
        Y = BacktestDataTDiff(data=y[slicer],split=split,dt=dt,diff_fcn=diff_fcn,start_period=start_period)
        # if you need this to backtest, you need to make sure that you remove the overlap between training data and test data differences
        # this will break when the test data minus the overlap leaves no data at all.
        if not Y.cbd_te(X[0].train).shape[0]:
            break
        yield X,Y


def backtest_SPSb(trajectories: [BacktestDataTDiff], y: [BacktestDataTDiff], bw: [float], compute_train: False):
    """
    if compute_train is True, then 
    """
    # TODO -- refactor all these if thens into something readable
    if isinstance(y,BacktestDataTDiff):
        y_values = y.d_train
    elif isinstance(y,list):
        y_values = [yaxis.train for yaxis in y]
    else:
        raise AssertionError
    model = SPSb([y.cbd_tr(traj.train) for traj in trajectories],y.cbd_tr(y_values),bw)

    ## Prediction
    # note that trajectories test data is cut with the BacktestDataTDiff.cbd_te to remove points where we have no groundtruth
    if model.vector_prediction:
        prediction, std, vec_spread = model.predict([y[0].cbd_te(t.test).ravel() for t in trajectories])
        if compute_train: # enable kill_zero_dist so we don't use the point being predicted.
            # note that we are cutting the training data with cbtd_te not cbtd_tr
            train_prediction, train_std, train_vec_spread = model.predict([y[0].cbd_te(t.train).ravel() for t in trajectories],kill_zero_dist=True)
    
    else: # scalar prediction
        prediction, std = model.predict([y.cbd_te(t.test).ravel() for t in trajectories])
        vec_spread = None
        if compute_train: # enable kill_zero_dist so we don't use the point being predicted.
            # note that we are cutting the training data with cbtd_te not cbtd_tr
            train_prediction, train_std = model.predict([y.cbd_te(t.train).ravel() for t in trajectories],kill_zero_dist=True)
            train_vec_spread = None
    
    ## Preparing output
    if model.vector_prediction:
        output_shape = (len(y),*y[0].d_test.shape)
        if compute_train:
            train_output_shape = (len(y),y[0].d_train.shape[0]-y[0].dt,y[0].d_train.shape[1])
            train_result = SPSbResult(pred = train_prediction.reshape(train_output_shape), groundtruth = [yaxis.d_train[:train_output_shape] for yaxis in y], std = train_std.reshape(train_output_shape), vec_spread = train_vec_spread.reshape(train_output_shape[1:]))
        
        else:
            train_result = None
        
        return SPSbResult(pred = prediction.reshape(output_shape), groundtruth = [yaxis.d_test for yaxis in y], std = std.reshape(output_shape), vec_spread = vec_spread.reshape(y[0].d_test.shape), train = train_result)
    
    else:  # scalar prediction
        if compute_train:
            train_output_shape = (y.d_train.shape[0]-y.dt,y.d_train.shape[1])
            train_result = SPSbResult(pred = train_prediction.reshape(train_output_shape), groundtruth = y.d_train[:train_output_shape[0]], std = train_std.reshape(train_output_shape), vec_spread = train_vec_spread)
        
        else:
            train_result = None
        return SPSbResult(pred = prediction.reshape(y.d_test.shape), groundtruth = y.d_test, std = std.reshape(y.d_test.shape), vec_spread = vec_spread, train = train_result)


def velocity_spsb(spsb_result: SPSbResult, y: BacktestDataTDiff, vel_dt_sigma: int = 1):
    """Computes the prediction of Velocity-SPSb, following
    
    Tacchella, Andrea, Dario Mazzilli, and Luciano Pietronero.
    "A dynamical systems approach to gross domestic product forecasting."
    Nature Physics 14.8 (2018): 861-865.

    Needs an SPSbResult, and a BacktestDataTDiff containing the quantity to be predicted.
    By default velocity's sigma is estimated from past velocities at dt=1, but this can be changed with the `vel_dt_sigma` parameter."""
    velocities_sigma_estimator = BacktestDataTDiff(
                                    data=y._data,
                                    split=y._split,
                                    dt=vel_dt_sigma,
                                    diff_fcn=y.diff_fcn,
                                    start_period=y.start_period)
    velocities_sigma = velocities_sigma_estimator.d_train.std(axis=0)
    # following eq. 4, Methods section
    velocities_weights = 1/velocities_sigma**2
    spsb_weights = 1/spsb_result.std**2 # right one
    velocity_spsb_prediction = (spsb_result.pred * spsb_weights) + (last_observed_velocity(y) * velocities_weights)
    # following eq. 5, Methods section
    velocity_spsb_var = 1/(spsb_weights + velocities_weights)
    # normalisation of prediction (eq 4)
    velocity_spsb_prediction = velocity_spsb_prediction * velocity_spsb_var
    # get std instead of var
    velocity_spsb_std = velocity_spsb_var**.5
    return SPSbResult(pred = velocity_spsb_prediction, groundtruth = spsb_result.groundtruth, std = velocity_spsb_std)

def optimize_SPSb_bandwidth(trajectories: [BacktestDataTDiff], y: [BacktestDataTDiff],
                            periods: int = 3,
                            error=error_dict['mae'], 
                            bw_guess=None, 
                            bw_bounds=None,
                            tol=1e-6):
    """Optimizes SPSb bandwidth along all directions on train data i.e. in-sample.

    The out-of-sample prediction made by backtest_SPSb() avoids making a prediction on the first `kill_years` years, so you can minimize error with respect to bandwidth on these years without any information from the test set leaking into the (bandwidth) metaparameter choice.

    Arguments:
        trajectories: same argument passed to backtest_SPSb() call for which we are optimizing bandwidth.
        y: same argument passed to backtest_SPSb() call for which we are optimizing bandwidth.
        periods: use last `periods` intervals training dataset as targets for the optimization prediction (test data will not be used at all)
        error: which cost function to use in order to optimize bandwidth.
        bw_guess: a guess for the optimizer to start the search. Must be iterable with a float for each element in trajectories (ie for each direction). See documentation of scipy.optimize.minimize. If 'auto' will either use the scipy.optimize.minimize()'s best guess or the mean of bw_bounds.
        bw_bounds: boundaries for search of the minimum. Must be iterable with a tuple of floats for each element in trajectories (ie for each direction). See documentation of scipy.optimize.minimize. If 'auto', will compute the distance distribution of tha data along each direction, and set the bounds for the minimum search to the 1st and 95th percentile of this distribution.
        tol: tolerance for the optimizer. See documentation of scipy.optimize.minimize. tol set at None gives you the highest precision. Empirically, a tol of 1e-5 results in big speedups (50 to 66%) and bandwidths that are ~3% different. again empirically, a difference of 3% in bandwidth results in a <10e-6 difference in MAE. so you might want to do huge sweeps with high tol, and then maybe look closer at interesting results with maximum precision.

    Returns:
        r: a vector of optimal bandwidths, one for each element in trajectories.
    """
    if not periods < trajectories[0].train_len:
        raise ValueError('`optimize_SPSb_bandwidth()`: Cannot optimize SPSb bandwidth because `periods=3` but test data is only {} periods long.'.format(trajectories[0].train_len))

    # this will activate N-dimensional optimization
    if bw_guess is None: bw_guess = [.5] * len(trajectories)
    if bw_bounds is None:
        bw_bounds = [(1e12*np.finfo(float).eps,np.finfo(float).max)] * len(trajectories) # limit to positive numbers

    if isinstance(y,list):
        y_values = [yaxis.d_train[:-periods] for yaxis in y]
    elif isinstance(y,BacktestDataTDiff):
        y_values = y.d_train[:-periods]
    def cost_fcn(bw):
        model = SPSb([traj.train[:-periods] for traj in trajectories],y_values,bw)
        if model.vector_prediction:
            # TODO -- error calculation should be reworked for vector prediction.
            prediction, std, vec_spread = model.predict([t.train[-periods:].ravel() for t in trajectories])
            return error(prediction, np.array([yaxis.d_train[-periods:].ravel() for yaxis in y]).T)
        else:
            prediction, std = model.predict([t.train[-periods:].ravel() for t in trajectories])
            return error(prediction, y.d_train[-periods:].ravel())

    r = minimize(cost_fcn,
                 x0=bw_guess,
                 bounds=bw_bounds,
                 tol=tol,
                 )

    # sometimes bandwidth goes to 0 for tolerance errors. In these cases, retry minimization with lower tolerance (slower, should not go to 0)
    retries = 0
    while any (r.x==0.):
        tol = tol/10.
        r = minimize(cost_fcn,
                 x0=bw_guess,
                 bounds=bw_bounds,
                 tol=tol,
                 )
        retries+=1
        if retries>100:
            raise ValueError('`optimize_SPSb_bandwidth()`: at least one optimal bandwidth == 0! Can\'t proceed.')        

    return r.x

def last_observed_velocity(y: BacktestDataTDiff):
    """For each observation, return the last observed velocity in the previous time interval."""
    d = np.vstack((y.d_train,y.d_test))
    prediction = d[:-y.dt][-y.d_test_len:]
    return prediction

def autocorrelation_prediction(y:BacktestDataTDiff, ignore_missing_data = False):
    prediction = last_observed_velocity(y)
    groundtruth = y.d_test
    # if we have too little data before start of test set to compute autocorrelation prediction for all:
    if prediction.shape[0]<y.d_test_len:
        if ignore_missing_data:
            groundtruth = groundtruth[-prediction.shape[0]:]
        else:
            raise ValueError('Autocorrelation prediction cannot be made for all example in the test set (not enough past data).')
    return SPSbResult(pred = prediction, groundtruth = groundtruth, std = None)

def random_prediction(y:BacktestDataTDiff):
    prediction = np.random.choice(y.d_train.ravel(), size=y.d_test.shape, replace = True)
    return SPSbResult(pred = prediction, groundtruth = y.d_test, std = None)


def distances_distribution(g, sample=None):
    """
    Computes all the distances between each two pairs of elements in float vector `g`. ie if g has N elements, will compute N*(N-1)/2 distances and return them in a vector.

    Arguments:
        g: np.ndarray of floats
        sample: number of elements to sample at random from g to compute the distances. Use if g is very big. Defaults to None, which uses all of g.

    Returns:
        distances: a np.ndarray of floats containing the N*(N-1)/2 distances computed.
    """
    g = g[np.isfinite(g)].ravel()
    if sample is not None:
        g = np.random.choice(g, sample, replace=True if sample >= g.size else False)
    return np.abs(np.triu(np.transpose([g]) - g)[np.triu_indices(len(g), k=1)])


def model_error(result: SPSbResult, error='mae'):
    """Computes the error of a model.

    Arguments:
        model: an SPSbResult object, which contains the SPSb predictions (i.e. after calling the SPSbBandwidthOptimizer.predict() method).
        error: a string which indicates the error function to use. See  SPSb.error_dict.
    """
    return error_dict[error](result.pred, result.groundtruth)


def model_error_vect(result: SPSbResult, error='abs'):
    """Computes the errors of a model, elementwise (i.e. prediction by prediction, not averaged).

    Arguments:
        result: an SPSbResult object, which contains the SPSb predictions (i.e. after calling the SPSbBandwidthOptimizer.predict() method).
        error: a string which indicates the error function to use. See  SPSb.error_dict_vect."""
    return error_dict_vect[error](result.pred, result.groundtruth)


def stack_error(result_list, error='mae', std_weigh=False):
    """
    Compute the error of a stacked model (i.e. where each prediction is the weighted average of the predictions of separate models).

    Arguments:
        result_list: a list of SPSbResult objects, each containing the SPSb predictions.
        error: a string which indicates the error function to use. See  SPSb.error_dict_vect.
        std_weigh: if False, all models will be weighed equally. If True, each model prediction will have weight inversely proportional to its standard deviation (ie the prediction error).

    Returns:
         error: The error of the stacked model.
    """
    preds = np.array([model.pred for model in result_list])
    if std_weigh:
        # weight predictions by 1/stds
        stds = np.array([1 / model.std for model in result_list])
        preds = (preds * stds).sum(axis=0) / stds.sum(axis=0)
    else:
        preds = preds.mean(axis=0)
    groundtruth = result_list[0].groundtruth
    return error_dict[error](preds, groundtruth)


def stack_error_improvement(result_list, error='mae', std_weigh=False):
    """ Computes error improvement obtained by stacking several models together.

    Defining minerror=min([error(x) for x in model_list]) and stack as the error of the stacked model, Stack Error Improvement is calculated as:
            (minerror - stack) / minerror

    Arguments:
        result_list: a list of SPSbResult objects, each containing the SPSb predictions.
        error: a string which indicates the error function to use. See  SPSb.error_dict_vect.
        std_weigh: if False, all models will be weighed equally. If True, each model prediction will have weight inversely proportional to its standard deviation (ie the prediction error).

    ReturnsL
        stack_error_improvement: Stack Error Improvement
    """
    # find minimum error
    minerror = np.min([res.errors[error] for res in result_list])
    # find stacked error
    stack = stack_error(result_list, error=error, std_weigh=std_weigh)
    return (minerror - stack) / minerror


def error_correlation(result1, result2):
    """Calculates the correlation of the errors of two models.

    Arguments:
        result1, result2: an SPSbResult object, which contains the SPSb predictions (i.e. after calling the SPSbBandwidthOptimizer.predict() method).

    Returns:
        corr: correlation of errors of the two models.
    """
    err1 = error_vect(result1.pred, result1.groundtruth)
    err2 = error_vect(result2.pred, result2.groundtruth)
    keep = np.isfinite(err1) * np.isfinite(err2)
    return np.corrcoef(x=err1[keep], y=err2[keep])[0, 1]


def stack_error_improvement_matrix(result_list, model_names, error='mae'):
    """Computes the stacked error improvement matrix, which for each element (i,j) contains the pairwise stacked error improvement of model_list i and j. Returns as pd.DataFrame.

    Arguments:
        result_list: a list of SPSbBandwidthOptimizer objects, each containing the SPSb predictions.
        model_names: a list of string with the names of the models. Will be used as column and row names in the returned pd.DataFrame.
        error: a string which indicates the error function to use. See  SPSb.error_dict_vect.

    Returns:
        stack_error_improvement_matrix: the stacked error improvement matrix, as a pd.DataFrame.
    """
    assert len(result_list) == len(model_names)
    n = len(result_list)
    # sort by increasing MSE of the model
    result_list, model_names = sort_n([result_list, model_names], key=lambda x: x.errors[error])
    combs = combinations(list(range(n)), 2)
    result = np.empty((n, n))
    np.fill_diagonal(result, 0)
    for n1, n2 in combs:
        result[n1, n2] = result[n2, n1] = stack_error_improvement([result_list[n1], result_list[n2]], error=error)
        if result[n1, n2] > 1:
            print(model_names[n1], model_names[n2])
    result = pd.DataFrame(result)
    result.columns = result.index = model_names
    return result


def best_model_from_stack_matrix(M):
    """finds best model by detecting the largest positive submatrix in M. returns observable list ordered by increasing model error."""
    included = [M.columns[0]]
    for obs in M.columns[1:]:
        # check if obs is orthogonal to at least one of the the observables in the included set
        for inc in included:
            if M.loc[obs, inc] > 0:
                include = True
        # now if it is parallel to at least one of the observable, reverse your choice of including it.
        for inc in included:
            if M.loc[obs, inc] <= 0:
                include = False
        if include: included.append(obs)
    return included


def best_model_from_stack_matrix_v2(M):
    """finds best model. returns observable list ordered by increasing model error.
    difference with V1: observables are sorted by increasing order of contribution
    to model improvement. it doesn't change results (doublecheck on several datasets)"""
    included = [M.columns[0]]
    # sort observables in order of increasing contribution to improvement
    _, sorted_obs = sort_n([M.loc[obs, :], M.columns[1:]], reverse=True)
    for obs in sorted_obs:
        # check if obs is orthogonal to at least one of the the observables in the included set
        for inc in included:
            if M.loc[obs, inc] > 0:
                include = True
        # now if it is parallel to at least one of the observable, reverse your choice of including it.
        for inc in included:
            if M.loc[obs, inc] <= 0:
                include = False
        if include: included.append(obs)
        return included
