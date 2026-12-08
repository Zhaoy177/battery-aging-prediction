import numpy as np
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, LeaveOneOut, KFold
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import Imported_modules.Handler_dataprocess as hdata

def Id_param_lcl(submodel_data, cell_type, param_to_identify, incl_category_flg):
    print("Identifying local parameter sub-models using LASSO...")
    print("Sub-model for identifying", param_to_identify)

    # Assemble data:
    # Only one beta_1 value per data series, grab the value of invariant data
    # variables for each data series to train with:
    # submodel_data = assemble_invariant_data(data_train);

    if incl_category_flg == 1:
        x = np.column_stack((submodel_data['TdegK'], submodel_data['soc'], submodel_data['U_a'], submodel_data[cell_type]))
    elif incl_category_flg == 0:
        x = np.column_stack((submodel_data['TdegK'], submodel_data['soc'], submodel_data['U_a']))
    else:
        x = np.column_stack((submodel_data['TdegK']))

    y = submodel_data[param_to_identify]
    cellNums = submodel_data['cellNum']

    # Generate possible descriptors for linear and multiplicative models:
    if incl_category_flg == 1:
        x0 = [x[:, 0], x[:, 1:3], x[:, 3:]]
        x0_vars = [['TdegK'], ['soc', 'U_a'], list(cell_type)]
    elif incl_category_flg == 0:
        x0 = [x[:, 0], x[:, 1:3]]
        x0_vars = [['TdegK'], ['soc', 'U_a']]
    else:
        x0_vars = [['TdegK']]

    if incl_category_flg == 1:
        xMult, xMult_vars = generate_features_multiplicative_xc(x0, x0_vars)
    elif incl_category_flg == 0:
        xMult, xMult_vars = generate_features_multiplicative(x0, x0_vars)
    else:
        # Handle the case when incl_category_flg is not 0 or 1
        pass

    # Identify linear sub-model descriptors
    if xMult.shape[0] >= 4:
        CV = 4  # 4 fold cross-validation for LASSO optimization.
        plotOpt = {'CVplot': 'On'}
    elif xMult.shape[0] >= 3:
        CV = 3  # 3 fold cross-validation for LASSO optimization.
        plotOpt = {'CVplot': 'On'}
    else:
        print("We choose not to do n fold validation because the dataset is small")
        CV = 'resubstitution'
        plotOpt = {'CVplot': 'Off'}
    
    plotOpt['lambdaplot'] = 'Off'  # The lambdaplot (see lasso help) is often uninterpretable.

    b1_multFitInfo = identify_descriptors_multiplicative(xMult, xMult_vars, y, CV, plotOpt)
    b1_mult_model = construct_func_handle(b1_multFitInfo['eq_1SE'], [var for sublist in x0_vars for var in sublist])
    
    # Reoptimize the models:
    fitOpt = {}
    if xMult.shape[0] >= 2:
        fitOpt['CV'] = 'LeaveOut'
    else:
        print("Due to small dataset, we don't do CV")
    
    fitOpt['bootstrap'] = 'Off'
    b1_mult_model_train = optimize(x, y, cellNums, b1_mult_model, b1_multFitInfo['p_1SE'], fitOpt)

    print("Multiplicative model R2adj: %0.3g" % b1_mult_model_train['R2adj'])

    # Plot a comparison of the results:
    plt.figure()
    plt.plot(submodel_data['TdegC'], y, 'ok', markersize=6, linewidth=1.5)
    plt.plot(submodel_data['TdegC'], b1_mult_model_train['y_fit'], '+b', markersize=6, linewidth=1.5)
    plt.xlabel('Temperature (°C)')
    plt.ylabel(r'$\beta$')
    plt.legend(['Locally fit values', 'Multiplicative sub-model'], loc='upper right')
    plt.title(f"Multiplicative sub-model: R^2_adj={b1_mult_model_train['R2adj']:.2g}, MAPE={b1_mult_model_train['MAPE']*100:.3g}%")
    plt.grid(True)
    plt.show()

    # Return the sub-model and fit info
    return b1_mult_model, b1_multFitInfo

def Id_param_glb(data, Cell_type, model_type, ratio_holdout):
    # Create training and validation sets
    cellNums = np.unique(data['cellNum'])
    # Consistent rng seed for reproducible test/train sets
    np.random.seed(680)  # This seed trains 660 gives okay results

    if (ratio_holdout == 0): # this setup will jsut show the training set fitting errors
        trainset = cellNums
        validationset = cellNums
    else:
        try:
            trainset, validationset = train_test_split(cellNums, test_size=ratio_holdout, random_state=680)
        except:
            print(f"Not enough data, has to do 50% splitting training and testing for {Cell_type}")
            trainset, validationset = train_test_split(cellNums, test_size=0.5, random_state=680)

    data_train = data[data['cellNum'].isin(trainset)]
    data_validation = data[data['cellNum'].isin(validationset)]

    if model_type == "Sigmoidal":
        print(" ")
        print("Identifying and optimizing sigmoidal model.")
        sigmoidal_model_bilevel = lambda p_gbl, p_lcl, x: p_gbl[0] - 2 * p_lcl[0] * (0.5 - (1 / (1 + np.exp((p_lcl[1] * abs(x[:]+1E-3)) ** p_lcl[2]))))
        p0_gbl = [1]
        p0_lcl = [0.1, 1e-2, 0.5]
    elif model_type == "Power":
        print(" ")
        print("Identifying and optimizing power law model.")
        power_model_bilevel = lambda p_gbl, p_lcl, x: p_gbl[0] - p_lcl[0] *abs(x[:]+1E-3) ** p_lcl[1]
        p0_gbl = [1]
        p0_lcl = [1e-2, 0.5]
    else:
        raise ValueError("Wrong Global Models")

    x = data_train['t'].values.reshape(-1, 1)
    y = data_train['qdis'].values
    cellNums = data_train['cellNum'].values

    if model_type == "Sigmoidal":
        sigmoidal_model_bilevel_training = optimize_bilevel_xc(x, y, cellNums, sigmoidal_model_bilevel, p0_gbl, p0_lcl)
        print(f'Sigmoidal local model MAE on training set: {sigmoidal_model_bilevel_training["MAE"] * 100:.3g}%')
    else:
        power_model_bilevel_training = optimize_bilevel_xc(x, y, cellNums, power_model_bilevel, p0_gbl, p0_lcl)
        print(f'Power local model MAE on training set: {power_model_bilevel_training["MAE"] * 100:.3g}%')

    plotOpt = {}
    plotOpt['layout'] = 'single axis'
    plotOpt['labels'] = ['Fit']
    plotOpt['colors'] = ['r', 'b' ,'g' ,'m', 'c', [0.9290, 0.6940, 0.1250], [0.4940, 0.1840, 0.5560]]
    plotOpt['xlabel'] = 'Time (days)'
    plotOpt['ylabel'] = 'Relative discharge capacity'

    if model_type == "Sigmoidal":
        plotOpt['title'] = f'q_dis = alpha_0 - 2*beta_1*(0.5-(1/(1+(alpha_2*t)^(alpha_3)))), Local MAE={sigmoidal_model_bilevel_training["MAE"]*100:.3g}%'
        plotOpt['confidenceInterval'] = []
        hdata.plot_capacity_fits(x[:, 0], sigmoidal_model_bilevel_training, data_train, plotOpt)
    else:
        plotOpt['title'] = f'q_dis = alpha_0 - beta_1*t^(beta_2), Local MAE={power_model_bilevel_training["MAE"]*100:.3g}%'
        plotOpt['confidenceInterval'] = []
        hdata.plot_capacity_fits(x[:, 0], power_model_bilevel_training, data_train, plotOpt)

    Res = {}
    submodel_data = hdata.assemble_invariant_data(data_train)
    x = np.column_stack((submodel_data['TdegK'], submodel_data['soc'], submodel_data['U_a']))
    if model_type == "Sigmoidal": 
        submodel_data['ExtentRange'] = sigmoidal_model_bilevel_training["p_lcl"][:, 0]
        submodel_data['RateConst'] = sigmoidal_model_bilevel_training["p_lcl"][:, 1]
        submodel_data['RecOrder'] = sigmoidal_model_bilevel_training["p_lcl"][:, 2]
    else:
        submodel_data['RateConst'] = power_model_bilevel_training["p_lcl"][:, 0]
        submodel_data['RecOrder'] = power_model_bilevel_training["p_lcl"][:, 1]

    Res['submodel_data'] = submodel_data
    Res['data_train'] = data_train
    Res['data_validation'] = data_validation
    Res['train_cellid'] = trainset
    Res['validation_cellid'] = validationset

    return Res


def Reid_param_glb(sigmoidal_model, p0, data_train, data_validation, Cell_type, incl_category_flg):
    # Assemble the data:
    if incl_category_flg:
        x_train = np.hstack((data_train['t'][:, np.newaxis], data_train['TdegK'][:, np.newaxis],
                             data_train['soc'][:, np.newaxis], data_train['U_a'][:, np.newaxis],
                             data_train[Cell_type]))
        x_validation = np.hstack((data_validation['t'][:, np.newaxis], data_validation['TdegK'][:, np.newaxis],
                                  data_validation['soc'][:, np.newaxis], data_validation['U_a'][:, np.newaxis],
                                  data_validation[Cell_type]))
    else:
        x_train = np.hstack((data_train['t'][:, np.newaxis], data_train['TdegK'][:, np.newaxis],
                             data_train['soc'][:, np.newaxis], data_train['U_a'][:, np.newaxis]))
        x_validation = np.hstack((data_validation['t'][:, np.newaxis], data_validation['TdegK'][:, np.newaxis],
                                  data_validation['soc'][:, np.newaxis], data_validation['U_a'][:, np.newaxis]))

    y_train = data_train['qdis']
    y_validation = data_validation['qdis']
    cellNums_train = data_train['cellNum']
    cellNums_validation = data_validation['cellNum']

    # Optimize with cross-validation and bootstrap resampling:
    if (len(np.unique(x_train[:, 1])) == 1) and (len(np.unique(x_train[:, 2])) == 1):
        print('Due to small dataset, we do not perform CV')
    else:
        fitOpt = {'CV': 'LeaveOut', 'bootstrap': 'On', 'bootstrapIterations': 10}
        print("Optimizing sigmoidal global model with CV and bootstrapping...")
        print("Note: bootstrapping of sigmoidal model may take several minutes.")
        sigmoidal_model_train = optimize(x_train, y_train, cellNums_train, sigmoidal_model, p0, fitOpt)
        print("Sigmoidal global model MAE on training set: {:.3g}%".format(sigmoidal_model_train["MAE"] * 100))

        # Plot global fit results:
        plotOpt = {
            'layout': 'individual axes',
            'labels': ['Fit'],
            'colors': ['r', 'b', 'g', 'm', 'c', [0.9290, 0.6940, 0.1250], [0.4940, 0.1840, 0.5560]],
            'xlabel': 'Time (weeks)',
            'ylabel': 'Relative C/5 DISCH capacity',
            'title': "q_dis = 1 - 2*beta_1*(0.5-(1/(1+exp((beta_2*t)^(beta_3))))), Global MAE={:.3g}%".format(sigmoidal_model_train["MAE"] * 100),
            'confidenceInterval': [5, 95]
        }
        hdata.plot_capacity_fits(x_train[:, 0], sigmoidal_model_train, data_train, plotOpt)

    # Test model on validation data:
    sigmoidal_model_validation = evaluate(x_validation, y_validation, sigmoidal_model, sigmoidal_model_train)
    print("Sigmoidal global model MAE on validation set: {:.3g}%".format(sigmoidal_model_validation["MAE"] * 100))

    plotOpt['title'] = "q_dis = 1 - 2*beta_1*(0.5-(1/(1+exp((beta_2*t)^(beta_3))))), Global Validation MAE={:.3g}%".format(sigmoidal_model_validation["MAE"] * 100)
    hdata.plot_capacity_fits(x_validation[:, 0], sigmoidal_model_validation, data_validation, plotOpt)


def optimize_bilevel_xc(x, y, cellNums, modelEq, p0_gbl, p0_lcl):
        # Scope p_lcl globally so we can grab it from inside the global optimization
    global p_lcl, y_fit_gbl

    def global_eq(p_gbl, x):
        global y_fit_gbl
        y_fit = np.zeros(len(x))
        iter = 0
        
        for cellNum in np.unique(cellNums):
            # Iteratively update p0_lcl to the previous result
            p0_lcl_1 = p_lcl[iter]
            mask = cellNums == cellNum
            x_lcl = x[mask]
            y_lcl = y[mask]
            lower_bounds = [0, 0, 0]  # Lower bounds for parameters, extent range, rate constant and reaction order
            upper_bounds = [1, np.inf, np.inf]   # Upper bounds for parameters, extent range, rate constant and reaction order
            bounds = (lower_bounds, upper_bounds)
            p_lcl[iter],_ = curve_fit(lambda x, *p: modelEq(p_gbl, p, x), x_lcl, y_lcl, \
                                      maxfev = 10000, p0=p0_lcl_1, bounds = bounds)
            y_fit[mask] = modelEq(p_gbl, p_lcl[iter], x_lcl)
            iter += 1
        
        y_fit_gbl = y_fit
        return y_fit

    p_lcl = np.ones((len(np.unique(cellNums)), 1)) * p0_lcl

    # Optimize the equation
    x = x.flatten()
    lower_bound = [0]  # Lower bounds for parameter, decaying offset
    upper_bound = [np.inf]   # Upper bounds for parameter, decaying offset
    bound = (lower_bound, upper_bound)
    p_gbl, _ = curve_fit(lambda x, *p: global_eq(p, x), x, y, maxfev = 10000, p0=p0_gbl, bounds = bound)
    #p_gbl, _ = curve_fit(lambda x, *p: p[0]*x*x + p[0]*x + p[0], x, y, p0=p0_gbl)  # this is a testing function
    y_fit = y_fit_gbl

    # Fit metrics
    R = y - y_fit
    MSD = np.mean(R)
    MAE = np.mean(np.abs(R))
    percentError = R / y
    percentError = percentError[~np.isinf(percentError) & ~np.isnan(percentError)]  # Remove NaN and Inf values
    MAPE = np.mean(np.abs(percentError))
    R2 = 1 - np.sum(R**2) / np.sum((y - np.mean(y))**2)
    DOF = len(y) - (len(p_gbl) + np.prod(p_lcl.shape))
    R2adj = 1 - (1 - R2) * (len(y) - 1) / DOF
    MSE = np.sum(R**2) / DOF
    RMSE = np.sqrt(MSE)

    # Assemble fitResult dictionary
    fitResult = {
        'x': x,
        'y': y,
        'y_fit': y_fit,
        'R': R,
        'p_gbl': p_gbl,
        'p_lcl': p_lcl,
        'MAE': MAE,
        'MAPE': MAPE,
        'R2': R2,
        'R2adj': R2adj,
        'MSE': MSE,
        'RMSE': RMSE,
        'MSD': MSD,
        'y_fit_boot': [],
        'R_boot': [],
        'p_boot': []
    }
    return fitResult

def identify_descriptors_multiplicative(x, xvars, y, CV, plotOpt):
    log_y = np.log(np.abs(y))
    
    if x.shape[1] >= 2:
        lasso_cv = LassoCV(cv=CV, random_state=np.random.seed(0), max_iter=10000)
        reg_mdl = lasso_cv.fit(x, log_y)
        BB_1SE = reg_mdl.coef_
        nonzero_params = BB_1SE != 0
        p_1SE = np.concatenate(([np.exp(reg_mdl.intercept_)], BB_1SE[nonzero_params]))
        Xvars_1SE = ['c_0'] + [xvars[i] for i, nonzero_param in enumerate(nonzero_params) if nonzero_param]
    else: # in case there is only one parameter
        p_1SE = y
        Xvars_1SE = ["c_0"]
    
    # Create equation string
    eq_1SE = 'p[0]'
    eq_str = 'c_0'
    for i, xvar in enumerate(Xvars_1SE[1:]):
        eq_1SE += f' * np.exp(p[{i+1}] * {xvar})'
        eq_str += f' * np.exp(c_{i+1} * {xvar})'
    
    print("Multiplicative equation:")
    print(eq_str)
    
    FitInfo = {
        'Xvars_1SE': Xvars_1SE,
        'eq_1SE': eq_1SE,
        'p_1SE': p_1SE
    }
    
    return FitInfo

def construct_func_handle(eq_string, xvars):
    # Replaces xvars with calls to an array, and returns a nice function handle
    for i, xvar in enumerate(xvars):
        array_idx = f'x[:, {i}]'
        eq_string = eq_string.replace(xvar, array_idx)
    
    eq_string = f'lambda x, *p: {eq_string}'
    eq_handle = eval(eq_string)
    
    return eq_handle

def generate_features_multiplicative_xc(X_in, Xvars_in):
    # Generate calendar storage features for exponential models

    # Feature generating operators
    def operatorA1(X, Xvars):
        # Take the square root of each input feature
        Xout = np.sqrt(X)
        Xoutvars = [f"({var}.^0.5)" for var in Xvars]
        return Xout, Xoutvars

    def operatorA2(X, Xvars):
        # Take the square of each input feature
        Xout = np.square(X)
        Xoutvars = [f"({var}.^2)" for var in Xvars]
        return Xout, Xoutvars

    def operatorA3(X, Xvars):
        # Take the cube of each input feature
        Xout = np.power(X, 3)
        Xoutvars = [f"({var}.^3)" for var in Xvars]
        return Xout, Xoutvars

    def operatorB1(X, Xvars):
        # Get the inverse of each feature
        Xout = np.reciprocal(X)
        Xoutvars = [f"(1./{var})" for var in Xvars]
        return Xout, Xoutvars

    def operatorC1(X1, X2, X1vars, X2vars):
        # Multiply all features by each other (not including by themselves)
        Xout = np.hstack([X1[:, np.newaxis] * X2[i, np.newaxis] for i in range(X2.shape[0])])
        Xoutvars = [f"{x1var}*{x2var}" for x1var in X1vars for x2var in X2vars]
        return Xout, Xoutvars

    # Convert one-dimensional arrays to two-dimensional by adding a new axis (column) for each array in X_in
    X = [x_array[:, np.newaxis] for x_array in X_in]
    # Extract the first element from each list in Xvars_in to get a single list of variable names
    Xvars = [var_list[0] for var_list in Xvars_in]

    for idx_group in range(len(X)):
        if idx_group == 0:
            A2_X, A2_Xvars = operatorA2(X[idx_group], Xvars[idx_group])
            X[idx_group] = np.column_stack([X[idx_group], A2_X])
            Xvars[idx_group] = Xvars[idx_group] + A2_Xvars
        else:
            A1_X, A1_Xvars = operatorA1(X[idx_group], Xvars[idx_group])
            A2_X, A2_Xvars = operatorA2(X[idx_group], Xvars[idx_group])
            A3_X, A3_Xvars = operatorA3(X[idx_group], Xvars[idx_group])
            X[idx_group] = np.column_stack([X[idx_group], A1_X, A2_X, A3_X])
            Xvars[idx_group] = Xvars[idx_group] + A1_Xvars + A2_Xvars + A3_Xvars

        B1_X, B1_Xvars = operatorB1(X[idx_group], Xvars[idx_group])
        X[idx_group] = np.column_stack([X[idx_group], B1_X])
        Xvars[idx_group] = Xvars[idx_group] + B1_Xvars

    X_c1, Xvars_c1 = operatorC1(X[0], X[1], Xvars[0], Xvars[1])
    X = np.column_stack([X, X_c1])

    Xvars = Xvars + Xvars_c1

    # Remove columns with infinities
    is_finite = np.all(np.isfinite(X[0]), axis=0)
    X_out = [x_array[:, is_finite] for x_array in X]
    Xvars_out = [Xvars[i] for i, is_finite_val in enumerate(is_finite) if is_finite_val]

    X_out = [np.column_stack([x_array, x_in[:, -1]]) for x_array, x_in in zip(X_out, X_in)]
    Xvars_out.append(Xvars_in[-1])

    X_c1, Xvars_c1 = operatorC1(X_out[-1], X_out[-1], Xvars_out[-1], Xvars_out[-1])
    X_out = [np.column_stack([x_array, x_c1]) for x_array, x_c1 in zip(X_out, X_c1)]
    Xvars_out = Xvars_out + Xvars_c1

    return X_out, Xvars_out

def generate_features_multiplicative(X, Xvars):
    # Generate calendar storage features for exponential models
    # Input:
    #   X (list): list of arrays with column vectors with input variables. Each list element is a set of input variables
    #            that have the same units and should not be multiplied together.
    #   Xvars (list): list of lists with variable names corresponding to the column in X with the same indices.
    # Output:
    #   Xout (array): array of output features, each column is a feature
    #   Xoutvars (list): list of descriptive strings for each feature

    # 1st: input features are modified: sqrt, squared, and cubed. Only apply to SOC and Ua features. Just square temperature.
    #   Operators A1, A2, A3

    def operatorA1(X, Xvars):
        # Take the square root of each input feature
        Xout = np.sqrt(X)
        #Xoutvars = [f"({var}^0.5)" for var in Xvars]
        Xoutvars = [f"({var}**0.5)" for var in Xvars]
        return Xout, Xoutvars

    def operatorA2(X, Xvars):
        # Take the square of each input feature
        Xout = np.square(X)
        #Xoutvars = [f"({var}^2)" for var in Xvars]
        Xoutvars = [f"({var}**2)" for var in Xvars]
        return Xout, Xoutvars

    def operatorA3(X, Xvars):
        # Take the cube of each input feature
        Xout = np.power(X, 3)
        #Xoutvars = [f"({var}^3)" for var in Xvars]
        Xoutvars = [f"({var}**3)" for var in Xvars]
        return Xout, Xoutvars

    def operatorB1(X, Xvars):
        # Get the inverse of each feature
        Xout = np.reciprocal(X)
        Xoutvars = [f"(1/{var})" for var in Xvars]
        return Xout, Xoutvars

    def operatorC1(X1, X2, X1vars, X2vars):
        # Multiply all features by each other (not including by themselves)
        numdatapoints = X1.shape[0]
        numfeaturevars = X1.shape[1] * X2.shape[1]
        Xout = np.zeros((numdatapoints, numfeaturevars))
        Xoutvars = []
        idxXout = 0
        for i in range(X1.shape[1]):
            for j in range(X2.shape[1]):
                Xout[:, idxXout] = X1[:, i] * X2[:, j]
                Xoutvars.append(f"{X1vars[i]}*{X2vars[j]}")
                idxXout += 1
        return Xout, Xoutvars

    Xout = []
    Xoutvars = []
    for idx_group in range(len(X)):
        if idx_group == 0:
            A2_X, A2_Xvars = operatorA2(X[idx_group], Xvars[idx_group])
            Xout.append(np.column_stack([X[idx_group], A2_X]))
            Xoutvars.append(Xvars[idx_group] + A2_Xvars)
        else:
            A1_X, A1_Xvars = operatorA1(X[idx_group], Xvars[idx_group])
            A2_X, A2_Xvars = operatorA2(X[idx_group], Xvars[idx_group])
            A3_X, A3_Xvars = operatorA3(X[idx_group], Xvars[idx_group])
            Xout.append(np.column_stack([X[idx_group], A1_X, A2_X, A3_X]))
            Xoutvars.append(Xvars[idx_group] + A1_Xvars + A2_Xvars + A3_Xvars)

        B1_X, B1_Xvars = operatorB1(X[idx_group], Xvars[idx_group])
        Xout[-1] = np.column_stack([Xout[-1], B1_X])
        Xoutvars[-1] = Xoutvars[-1] + B1_Xvars

    # 3rd: all input features of different units are multiplied by one another
    X_c1, Xvars_c1 = operatorC1(Xout[0], Xout[1], Xoutvars[0], Xoutvars[1])
    Xout.append(X_c1)
    Xoutvars.append(Xvars_c1)

    # unwrap the groups of X and Xvars and combine to get Xout and Xoutvars
    Xout = np.column_stack(Xout)
    Xoutvars = [var for sublist in Xoutvars for var in sublist]

    # Remove any columns with infinities. This could be for a number of reasons.
    # The most obvious is that SOC can equal 0, and 1/0 = Inf. Also, there are many exponential functions
    # with complicated inputs, which can run away sometimes.
    is_finite = np.all(np.isfinite(Xout), axis=0)
    Xout = Xout[:, is_finite]
    Xoutvars = [var for var, is_finite_val in zip(Xoutvars, is_finite) if is_finite_val]

    return Xout, Xoutvars


def optimize(x, y, cellNums, modelEq, p0, fitOpt):
    # Weight data series evenly:
    weights = evenlyWeightDataSeries(len(y), cellNums)
    
    # Optimize the modelEq over the entire data set:
    try:
        p, _ = curve_fit(modelEq, x, y, maxfev = 10000, p0=p0, sigma=weights, absolute_sigma=True)
        y_fit = modelEq(x, *p)
    except:
        constant_model = lambda x, *p: p * np.ones_like(x)  # added by XC
        p, _ = curve_fit(constant_model, x[:, 0], y, p0=p0[0], maxfev = 10000, sigma=weights, absolute_sigma=True)  # added by XC
        #p, _ = curve_fit(constant_model, x[:,0], y, maxfev = 10000, p0=p0[0])
        y_fit = constant_model(x[:, 0], *p)  # added by XC

    # Calculate unweighted residual errors:
    R = y - y_fit

    # Calculate cross-validation error:
    if 'CV' in fitOpt:
        R_CV = runCrossValidation(x, y, cellNums, modelEq, p0, fitOpt)
    else:
        R_CV = []

    # Calculate uncertainty by bootstrap resampling:
    if 'bootstrap' in fitOpt and fitOpt['bootstrap'] == 'On':
        y_fit_boot, R_boot, p_boot = runBootstrapResampling(x, y, cellNums, modelEq, p, fitOpt)
    else:
        y_fit_boot = []
        R_boot = []
        p_boot = []

    # Fit metrics:
    # Mean signed difference:
    MSD = np.sum(R) / len(R)
    # Mean absolute error:
    MAE = np.sum(np.abs(R)) / len(y)
    # Mean absolute percent error:
    percentError = R / y
    percentError = percentError[np.isfinite(percentError)]  # x/y can equal NaN or Inf if y=0
    MAPE = np.sum(np.abs(percentError)) / len(y)
    # Coefficient of determination:
    R2 = 1 - np.sum(R**2) / np.sum((y - np.mean(y))**2)
    # Adjusted coefficient of determination:
    DOF = len(y) - len(p)
    R2adj = 1 - (1 - R2) * (len(y) - 1) / DOF
    # Mean squared error:
    MSE = np.sum(R**2) / DOF
    RMSE = np.sqrt(MSE)
    # Cross-validation MSE:
    if len(R_CV) > 0:
        MSE_CV = np.sum(R_CV**2) / DOF
    else:
        MSE_CV = None

    # Assemble fitResult dictionary:
    fitResult = {
        'x': x,
        'y': y,
        'y_fit': y_fit,
        'R': R,
        'p': p,
        'MAE': MAE,
        'MAPE': MAPE,
        'R2': R2,
        'R2adj': R2adj,
        'MSE': MSE,
        'RMSE': RMSE,
        'MSE_CV': MSE_CV,
        'MSD': MSD,
        'y_fit_boot': y_fit_boot,
        'R_boot': R_boot,
        'p_boot': p_boot
    }

    return fitResult


def runCrossValidation(x, y, cellNums, modelEq, p0, fitOpt):
    unique_cellNums = np.unique(cellNums)
    if fitOpt['CV'] == 'LeaveOut':
        cv = LeaveOneOut()
    elif fitOpt['CV'] == 'KFold':
        if 'CV_Folds' not in fitOpt:
            raise ValueError("Must include number of folds for K-fold CV in fitOpt.CV_Folds.")
        cv = KFold(n_splits=fitOpt['CV_Folds'])
    else:
        raise ValueError("Must specify type of cross-validation folds.")

    R_CV = []
    for train_index, test_index in cv.split(unique_cellNums):
        # CV training data:
        train_cells = unique_cellNums[train_index]
        train_mask = np.isin(cellNums, train_cells)
        x_train = x[train_mask]
        y_train = y[train_mask]

        # CV test data:
        test_cells = unique_cellNums[test_index]
        test_mask = np.isin(cellNums, test_cells)
        x_test = x[test_mask]
        y_test = y[test_mask]

        # Optimize
        weights = evenlyWeightDataSeries(len(y_train), cellNums[train_mask])

        try:
            p_CV, _ = curve_fit(modelEq, x_train, y_train, p0=p0)
            # Predict test data:
            y_pred = modelEq(x_test, *p_CV)
        except:
            constant_model = lambda x, *p: p* np.ones_like(x)  # added by XC
            p_CV, _ = curve_fit(constant_model, x_train[:, 0], y_train, p0=p0[0])  # added by XC
            y_pred = constant_model(x_test[:, 0], *p_CV)  # added by XC

        R_CV = np.concatenate((R_CV, y_test - y_pred))

    return R_CV


def runBootstrapResampling(x, y, cellNums, modelEq, p0, fitOpt):
    # Train the model on bootstrap resampled data sets.
    if 'bootstrapIterations' not in fitOpt:
        raise ValueError("fitOpt dictionary must include field 'bootstrapIterations' with a numerical value.")

    # Create a matrix of random data indices to randomly sample
    # with replacement the x and y data for bootstrapping. Data series are
    # randomly resampled rather than data points.
    unique_cellNums = np.unique(cellNums)
    num_cells = len(unique_cellNums)
    np.random.seed()
    randomIndices = np.random.randint(0, num_cells, size=(num_cells, fitOpt['bootstrapIterations']))

    # Instantiate result variables:
    y_fit_boot = []
    R_boot = []
    p_boot = []

    for i in range(fitOpt['bootstrapIterations']):
        # Get the randomly resampled data and optimize:
        boot_cells = unique_cellNums[randomIndices[:, i]]
        x_rand = []
        y_rand = []
        boot_data_series_num = []
        data_series_idx = 1

        for cellNum in boot_cells:
            mask = cellNums == cellNum
            x_rand.append(x[mask])
            y_rand.append(y[mask])

            # Re-number the data series for weighting resampled data series
            # evenly (cellNums are not unique to each data series due to
            # bootstrap resampling).
            boot_data_series_num.extend([data_series_idx] * np.sum(mask))
            data_series_idx += 1

        x_rand = np.concatenate(x_rand)
        y_rand = np.concatenate(y_rand)

        # x_rand = np.concatenate([x[cellNums == cellNum] for cellNum in boot_cells])
        # y_rand = np.concatenate([y[cellNums == cellNum] for cellNum in boot_cells])

        # Optimize on the resampled data:
        weights = evenlyWeightDataSeries(len(y_rand), boot_data_series_num)

        try:
            p_boot_iter, _ = curve_fit(modelEq, x_rand, y_rand, p0=p0, maxfev = 10000, sigma=weights, absolute_sigma=True)
            y_fit_iter = modelEq(x, *p_boot_iter)
        except:
            # Define optimization options for least squares fitting
            #options = {'ftol': 1e-8}
            # Perform the weighted least squares fit
            constant_model = lambda x, *p: p * np.ones_like(x)  # added by XC
            p_boot_iter, _ = curve_fit(constant_model, x[:, 0], y, p0=p0[0], maxfev = 10000)  # added by XC
            y_fit_iter = constant_model(x[:, 0], *p_boot_iter)  # added by XC

        # Calculate the prediction over all the data:
        p_boot.append(p_boot_iter)
        y_fit_boot.append(y_fit_iter)
        R_boot_iter = y - y_fit_iter
        R_boot.append(R_boot_iter)

    y_fit_boot = np.array(y_fit_boot).T
    R_boot = np.array(R_boot).T

    return y_fit_boot, R_boot, p_boot


def evenlyWeightDataSeries(len_data, cellNums):
    # Weight the data so that each cell's data is equally considered.
    # Often, cells that degrade quickly have fewer data points than cells that degrade
    # slowly, and thus receive less weight if optimized using evenly weighted
    # data points rather than evenly weighted data series.
    # Without weights, each data point has a weight of 1, so total weight is equal to len_data.

    weights = np.ones(len_data)
    unique_cellNums, counts = np.unique(cellNums, return_counts=True)

    for cellNum, count in zip(unique_cellNums, counts):
        mask = cellNums == cellNum
        len_data_series = np.sum(mask)
        weights[mask] *= len_data / (len(unique_cellNums) * len_data_series)

    return weights

def evaluate(x, y, modelEq, model_training_fitResult):
    # Evaluate the model over the data
    p = model_training_fitResult['p']
    y_fit = modelEq(p, x)
    
    # Calculate unweighted residual errors:
    R = y - y_fit
    
    # If there are bootstrapped parameter values, evaluate the model with each
    # param values from each iteration.
    if 'p_boot' in model_training_fitResult:
        p_boot = model_training_fitResult['p_boot']
        y_fit_boot = np.array([modelEq(p_boot_iter, x) for p_boot_iter in p_boot])
        R_boot = y - y_fit_boot
    else:
        p_boot = None
        y_fit_boot = None
        R_boot = None

    # Fit metrics:
    # Mean signed difference:
    MSD = np.sum(R) / len(R)
    # Mean absolute error:
    MAE = np.sum(np.abs(R)) / len(y)
    # Mean absolute percent error:
    percentError = R / y
    percentError = percentError[~np.isinf(percentError) & ~np.isnan(percentError)]  # x/y can equal NaN or Inf if y=0
    MAPE = np.sum(np.abs(percentError)) / len(y)
    # Coefficient of determination:
    R2 = 1 - np.sum(R ** 2) / np.sum((y - np.mean(y)) ** 2)
    # Adjusted coefficient of determination:
    DOF = len(y) - len(p)
    R2adj = 1 - (1 - R2) * (len(y) - 1) / DOF
    # Mean squared error:
    MSE = np.sum(R ** 2) / DOF
    RMSE = np.sqrt(MSE)

    # Assemble evalResult dictionary:
    evalResult = {
        'x': x,
        'y': y,
        'y_fit': y_fit,
        'R': R,
        'p': p,
        'MAE': MAE,
        'MAPE': MAPE,
        'R2': R2,
        'R2adj': R2adj,
        'MSE': MSE,
        'RMSE': RMSE,
        'MSD': MSD,
        'y_fit_boot': y_fit_boot,
        'R_boot': R_boot,
        'p_boot': p_boot
    }
    
    return evalResult


