classdef LNModelCV < handle
  % LNMODELCV Cross-validated Linear-Nonlinear model with automatic hyperparameter selection
  %   LNModelCV performs k-fold cross-validation to select optimal regularization
  %   parameters, then trains a final model on all data using the best parameters.
  %   
  %   Supports two data configurations:
  %   1. Multi-rep: y has multiple columns (reps), each rep is a CV fold
  %   2. Single-rep: y has one column, data split into k folds
  %
  %   Usage:
  %       modelCV = lnModel.LNModelCV(20, 'poireglin', ...
  %           'regCValues', logspace(-3, 1, 10), 'scoring', 'objective')
  %       modelCV.fit(stimulus, responses, baseline)
  %       yPred = modelCV.predict(testStimulus, testBaseline)
  %
  %   See also: LNModel, train, predict

  properties
    NLags
    BaseModel       % Template LNModel instance
    BestModel       % Final trained model with best regC on all data
    RegCValues      % Grid of regularization values to test
    NFolds          % Number of CV folds
    Scoring         % Scoring metric ('objective', 'cross_corr')
    BestRegC        % Optimal regularization parameter
    CvResults       % CV scores: [nRegC x nFolds] matrix
    MeanCvScores    % Mean CV score for each regC value
    MultiRep        % Boolean: true for multi-rep data, false for single-rep
    UserData        % Placeholder for use-case specific additional data
  end
  
  methods
    function obj = LNModelCV(nLags, modelType, varargin)
      % LNMODELCV Constructor for cross-validated LN model
      %   LNMODELCV(NLAGS, MODELTYPE) creates CV model with default parameters
      %   
      %   LNMODELCV(NLAGS, MODELTYPE, 'regCValues', VALUES) sets regularization grid
      %   LNMODELCV(..., 'nFolds', K) sets number of folds (ignored for multi-rep data)
      %   LNMODELCV(..., 'scoring', METRIC) sets scoring metric ('objective' or 'cross_corr')
      %
      %   Parameters:
      %       regCValues - Vector of regularization values (default: logspace(-4, 2, 10))
      %       nFolds     - Number of CV folds for single-rep data (default: 5)
      %       scoring    - Scoring metric: 'objective' (default) or 'cross_corr'
      %
      %   Example:
      %       modelCV = lnModel.LNModelCV(20, 'poireglin', 'regCValues', logspace(-3, 1, 8))
      
      % Input parsing
      p = inputParser;
      addRequired(p, 'nLags', @isnumeric);
      addRequired(p, 'modelType', @ischar);
      addParameter(p, 'regCValues', logspace(-4, 1, 6), @isnumeric);
      addParameter(p, 'nFolds', [], @isnumeric);
      addParameter(p, 'scoring', 'objective', @(x) ismember(x, {'objective', 'cross_corr'}));
      parse(p, nLags, modelType, varargin{:});
      
      % Initialize properties
      obj.NLags = nLags;
      obj.BaseModel = lnModel.LNModel(nLags, modelType);
      obj.RegCValues = p.Results.regCValues;
      obj.NFolds = p.Results.nFolds;
      obj.Scoring = p.Results.scoring;
      obj.BestModel = [];
      obj.BestRegC = [];
      obj.CvResults = [];
      obj.MeanCvScores = [];
      obj.MultiRep = [];
    end
    
    function fit(obj, X, y, varargin)
      % FIT Perform cross-validation and train final model with best parameters
      %   FIT(X, Y) fits model using stimulus matrix X and response vector/matrix Y
      %   
      %   FIT(X, Y, BASELINE) fits model with baseline offset
      %
      %   The method:
      %   1. Detects data configuration (multi-rep vs single-rep)
      %   2. Creates appropriate CV folds
      %   3. Performs grid search over regC values
      %   4. Trains final model on all data with best regC
      %
      %   Example:
      %       modelCV.fit(stimulus, responses, baseline)
      
      % Input parsing for baseline
      if nargin > 3
        baseline = varargin{1};
      else
        baseline = [];
      end
      
      % Detect data configuration and create folds
      obj.MultiRep = size(y, 2) > 1;
      [trainFolds, testFolds] = obj.createFolds(X, y);
      
      % Initialize results storage
      obj.CvResults = zeros(length(obj.RegCValues), obj.NFolds);
      
      % Grid search with cross-validation
      fprintf('LNModelCV: Starting %d-fold CV with %d regC values...\n', obj.NFolds, length(obj.RegCValues));
      tic;
      
      for i = 1:length(obj.RegCValues)
        fprintf('  regC %d/%d (%.2e): ', i, length(obj.RegCValues), obj.RegCValues(i));
        foldTimes = zeros(1, obj.NFolds);
        
        for fold = 1:obj.NFolds
          foldStart = tic;
          % Train model on training fold
          tempModel = lnModel.LNModel(obj.BaseModel.NLags, obj.getModelTypeName());
          
          % Prepare training and test data for this fold
          [X_train, y_train, baseline_train] = obj.prepareData(X, y, baseline, trainFolds{fold});
          [X_test, y_test, baseline_test] = obj.prepareData(X, y, baseline, testFolds{fold});
          
          % Train with current regC value
          tempModel.fit(X_train, y_train, baseline_train, 'regC', obj.RegCValues(i));
          
          % Score on test fold
          obj.CvResults(i, fold) = obj.computeScore(tempModel, X_test, y_test, baseline_test);
          
          foldTimes(fold) = toc(foldStart);
        end
        
        % Report progress for this regC value
        meanScore = mean(obj.CvResults(i, :));
        meanTime = mean(foldTimes);
        fprintf('score=%.4f, avg_time=%.2fs\n', meanScore, meanTime);
      end
      
      % Select best regC and report results
      obj.MeanCvScores = mean(obj.CvResults, 2);
      [~, bestIdx] = max(obj.MeanCvScores);
      obj.BestRegC = obj.RegCValues(bestIdx);
      
      totalTime = toc;
      fprintf('LNModelCV: Complete in %.1fs. Best regC=%.2e (score=%.4f)\n', ...
              totalTime, obj.BestRegC, obj.MeanCvScores(bestIdx));
      
      % Train final model on all data with best regC
      fprintf('LNModelCV: Training final model with best regC...\n');
      obj.BestModel = lnModel.LNModel(obj.BaseModel.NLags, obj.getModelTypeName());
      
      % Prepare data for final training (empty indices = use all data)
      [X_final, y_final, baseline_final] = obj.prepareData(X, y, baseline, []);
      obj.BestModel.fit(X_final, y_final, baseline_final, 'regC', obj.BestRegC);
      fprintf('LNModelCV: Final model training complete.\n');
    end
    
    function [trainFolds, testFolds] = createFolds(obj, X, y)
      % CREATEFOLDS Create cross-validation folds based on data configuration
      
      if obj.MultiRep
        % Multi-rep configuration: each repetition is a fold
        obj.NFolds = size(y, 2);
        
        trainFolds = cell(obj.NFolds, 1);
        testFolds = cell(obj.NFolds, 1);
        
        for fold = 1:obj.NFolds
          trainFolds{fold} = setdiff(1:obj.NFolds, fold);  % All other reps
          testFolds{fold} = fold;  % Current rep
        end
        
      else
        % Single-rep configuration: standard k-fold CV
        if isempty(obj.NFolds)
          obj.NFolds = 4;  % Default to 4-fold CV
        end
        
        nTrials = size(X, 1);
        indices = 1:nTrials;
        foldSize = floor(nTrials / obj.NFolds);
        
        trainFolds = cell(obj.NFolds, 1);
        testFolds = cell(obj.NFolds, 1);
        
        for fold = 1:obj.NFolds
          % Define test indices for this fold
          startIdx = (fold - 1) * foldSize + 1;
          if fold == obj.NFolds
            endIdx = nTrials;  % Last fold gets remaining trials
          else
            endIdx = fold * foldSize;
          end
          
          testFolds{fold} = indices(startIdx:endIdx);
          trainFolds{fold} = setdiff(indices, testFolds{fold});
        end
      end
    end
    
    function [X_out, y_out, baseline_out] = prepareData(obj, X, y, baseline, indices)
      % PREPAREDATA Handle data preparation for both multi-rep and single-rep configurations
      %   For multi-rep: replicate X, flatten selected columns of y
      %   For single-rep: apply indexing to select subset of data
      %   
      %   INDICES can be:
      %   - For CV: row indices for single-rep, column indices for multi-rep  
      %   - For final training: [] (use all data)
      
      if obj.MultiRep
        if isempty(indices)
          % Final training: use all reps
          nReps = size(y, 2);
          X_out = repmat(X, [nReps, 1]);
          y_out = y(:);
          if ~isempty(baseline) && ~isscalar(baseline)
            baseline_out = repmat(baseline, [nReps, 1]);
            baseline_out = baseline_out(:);
          else
            baseline_out = baseline;
          end
        else
          % CV: use specified rep indices
          nSelectedReps = length(indices);
          X_out = repmat(X, [nSelectedReps, 1]);
          y_out = y(:, indices);
          y_out = y_out(:);
          if ~isempty(baseline) && ~isscalar(baseline)
            baseline_out = repmat(baseline, [nSelectedReps, 1]);
            baseline_out = baseline_out(:);
          else
            baseline_out = baseline;
          end
        end
      else
        % Single-rep configuration
        if isempty(indices)
          % Final training: use all data
          X_out = X;
          y_out = y;
          baseline_out = baseline;
        else
          % CV: use specified row indices
          X_out = X(indices, :);
          y_out = y(indices);
          if ~isempty(baseline) && ~isscalar(baseline)
            baseline_out = baseline(indices);
          else
            baseline_out = baseline;
          end
        end
      end
    end
    
    function score = computeScore(obj, model, X_test, y_test, baseline_test)
      % COMPUTESCORE Compute cross-validation score for given model and test data
      
      switch obj.Scoring
        case 'objective'
          % Use unregularized objective function (negative for maximization)
          if ~isempty(baseline_test)
              zBaseline = model.ModelType.linkFunction(baseline_test);
          else
            zBaseline = 0;
          end
          
          % Pad test stimulus for consistent filter2 output size
          X_test_padded = model.padStimulus(X_test);
          
          % Compute unregularized objective (negate for maximization in CV)
          includeRegularization = false;
          score = -model.ModelType.computeObjective(X_test_padded, y_test, zBaseline, model.ReceptiveField, includeRegularization);
          
        case 'cross_corr'
          % Compute cross-correlation between predictions and responses
          yPred = model.predict(X_test, baseline_test);
          if obj.MultiRep
            y_test = y_test(:);  % Flatten multi-rep test data
            yPred = repmat(yPred, length(yPred), 1);
          end
          score = corr(yPred, y_test);
          
        otherwise
          error('Unknown scoring metric: %s', obj.Scoring);
      end
    end
    
    function modelType = getModelTypeName(obj)
      % GETMODELTYPENAME Get string name of the model type
      modelType = obj.BaseModel.ModelType.MODEL_NAME;
    end
    
    % Delegate methods to bestModel
    function yPred = predict(obj, X, varargin)
      % PREDICT Generate predictions using the best trained model
      if isempty(obj.BestModel)
        error('Model must be fitted before making predictions. Call fit() first.');
      end
      yPred = obj.BestModel.predict(X, varargin{:});
    end
    
    function filters = getSeparableFilters(obj)
      % GETSEPARABLEFILTERS Get separable temporal and spatial filters from best model
      if isempty(obj.BestModel)
        error('Model must be fitted before accessing filters. Call fit() first.');
      end
      filters = obj.BestModel.getSeparableFilters();
    end
    
    function filter = getCombinedFilter(obj)
      % GETCOMBINEDFILTER Get combined non-separable filter from best model
      if isempty(obj.BestModel)
        error('Model must be fitted before accessing filters. Call fit() first.');
      end
      filter = obj.BestModel.getCombinedFilter();
    end
    
    function bias = getBias(obj)
      % GETBIAS Get bias term from best model
      if isempty(obj.BestModel)
        error('Model must be fitted before accessing bias. Call fit() first.');
      end
      bias = obj.BestModel.getBias();
    end
  end
end