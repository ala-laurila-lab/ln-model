classdef LNModel < handle & dynamicprops
  
  properties
    NLags
    ReceptiveField
    RfEstimator
    ModelType
    DebugLevel
    FixedBaseline
    UserData        % Placeholder for use-case specific additional data
  end
   
  methods
    function obj = LNModel(nLags, modelType, varargin)
      % LNMODEL Constructor for Linear-Nonlinear model
      %   LNMODEL(NLAGS) creates LN model with specified temporal lags using default 'poireglin' model
      %   
      %   LNMODEL(NLAGS, MODELTYPE) creates LN model with specific model type:
      %   - NLAGS: number of temporal lags for receptive field
      %   - MODELTYPE: 'poireglin', 'poireg', 'linreg', or 'logreg'
      %
      %   LNMODEL(NLAGS, MODELTYPE, 'regC', VALUE) sets regularization parameter
      %
      %   Creates a complete LN model framework with receptive field estimation
      %   and automatic optimization method selection based on model type.
      %
      %   Example:
      %       model = LNModel(10, 'poireglin')
      %       model = LNModel(20, 'poireg', 'regC', 1e-2)
      %
      %   See also: fit, predict, getSeparableFilters

      % Input parsing
      p = inputParser;
      addRequired(p, 'nLags', @isnumeric);
      addOptional(p, 'modelType', 'poireglin', @ischar);
      addParameter(p, 'regC', [], @isnumeric);
      parse(p, nLags, modelType, varargin{:});
      
      % Main logic - initialize model components
      obj.NLags = nLags;
      obj.DebugLevel = 0;
      obj.FixedBaseline = false;
      
      obj.configure(p.Results.modelType);
      
      obj.ReceptiveField = lnModel.rf.ReceptiveField(nLags, obj.FixedBaseline);
      obj.RfEstimator = lnModel.rf.RFEstimator(obj.DebugLevel);
    end
      
    function configure(obj, modelType)
      switch modelType
          case 'poireglin'
            obj.ModelType = lnModel.models.PoiRegLinModel();
          case 'poireg'
            obj.ModelType = lnModel.models.PoiRegModel();
          case 'linreg'
            obj.ModelType = lnModel.models.LinRegModel();
          case 'logreg'
            obj.ModelType = lnModel.models.LogRegModel();
          otherwise
            error('Unknown model type: %s', modelType);
        end
      end
      
    function fit(obj, X, y, varargin)
      % FIT Fit receptive field model to stimulus-response data
      %   FIT(X, Y) fits model using stimulus matrix X and response vector Y
      %   
      %   FIT(X, Y, BASELINE) fits model with fixed baseline offset:
      %   - X: stimulus matrix [nTimePoints x nSpatialDims]
      %   - Y: response vector [nTimePoints x 1]
      %   - BASELINE: scalar or vector baseline offset (optional)
      %
      %   FIT(X, Y, 'regC', VALUE) sets regularization strength
      %   FIT(X, Y, 'k', VALUE) sets k parameter for 'poireglin' models
      %
      %   Uses alternating optimization to estimate separable temporal and
      %   spatial filters. Automatically selects appropriate optimization
      %   method based on model type (Newton's method vs closed-form).
      %
      %   Example:
      %       model.fit(stimulus, responses)
      %       model.fit(stimulus, responses, baseline, 'regC', 1e-2)
      %
      %   See also: predict, getSeparableFilters

      % Input parsing
      p = inputParser;
      addOptional(p, 'baseline', [], @(x) isempty(x) || isnumeric(x));
      addParameter(p, 'regC', [], @isnumeric);
      addParameter(p, 'k', [], @isnumeric);
      parse(p, varargin{:});
      
      % Main logic - prepare data and train model
      baseline = p.Results.baseline;
      if isempty(baseline)
        zBaseline = 0;
        obj.FixedBaseline = false;
      elseif isscalar(baseline) || numel(baseline) == numel(y)
        obj.FixedBaseline = true;
        zBaseline = obj.ModelType.linkFunction(baseline);
      else
        error('Baseline must be empty, scalar, or same length as y');
      end
      
      obj.ReceptiveField.initializeFilters([obj.NLags, size(X, 2)]);
      XPad = obj.padStimulus(X);
      
      if ~isempty(p.Results.regC)
        obj.ModelType.regC = p.Results.regC;
      end
      
      if strcmp(obj.ModelType.MODEL_NAME, 'poireglin') && ~isempty(p.Results.k)
        obj.ModelType.k = p.Results.k;
      end
      
      obj.ReceptiveField.FixedBaseline = obj.FixedBaseline;
      obj.RfEstimator.DebugLevel = obj.DebugLevel;
      obj.RfEstimator.estimate(XPad, y, zBaseline, obj.ModelType, obj.ReceptiveField);
      obj.ReceptiveField.normalizeSpatialFilter();
    end
      
    function yHat = predict(obj, X, varargin)
      % PREDICT Generate model predictions for new stimulus data
      %   YHAT = PREDICT(X) generates predictions for stimulus matrix X
      %   
      %   YHAT = PREDICT(X, BASELINE) includes baseline offset:
      %   - X: stimulus matrix [nTimePoints x nSpatialDims]
      %   - BASELINE: scalar or vector baseline offset (required if model was trained with baseline)
      %
      %   Applies learned receptive field to stimulus using spatiotemporal
      %   convolution, then transforms through inverse link function to
      %   generate predicted responses.
      %
      %   Example:
      %       predictions = model.predict(testStimulus)
      %       predictions = model.predict(testStimulus, baseline)
      %
      %   See also: train, getSeparableFilters

      % Input parsing
      p = inputParser;
      addOptional(p, 'baseline', [], @(x) isempty(x) || isnumeric(x));
      parse(p, varargin{:});
      
      % Main logic - generate predictions
      baseline = p.Results.baseline;
      
      if obj.FixedBaseline && isempty(baseline)
        error('Model was trained with a baseline - baseline argument is required for prediction');
      elseif ~obj.FixedBaseline && ~isempty(baseline)
        error('Model was trained without a baseline - baseline argument should not be provided');
      end
      
      if isempty(baseline)
        zBaseline = 0;
      elseif isscalar(baseline) || numel(baseline) == numel(size(X, 1))
        zBaseline = obj.ModelType.linkFunction(baseline);
      else
        error('Baseline must be empty, scalar, or the same length X');
      end
      
      XPad = obj.padStimulus(X);
      z = obj.ReceptiveField.computeSimilarity(XPad, zBaseline);
      yHat = obj.ModelType.invLinkFunction(z);
    end
      
    function updateFilter(obj, w, filterId)
      obj.ReceptiveField.updateFilter(w, filterId);
    end

    function filters = getSeparableFilters(obj)
      filters = obj.ReceptiveField.getSeparableFilters();
    end

    function filter = getCombinedFilter(obj)
      filter = obj.ReceptiveField.getCombinedFilter();
    end

    function bias = getBias(obj)
      bias = obj.ReceptiveField.getBias();
    end

    function XPadded = padStimulus(obj, X)
      % PADSTIMULUS Pad stimulus matrix with zeros for temporal lag handling
      %   XPADDED = PADSTIMULUS(X) pads stimulus matrix with nLags-1 zeros at beginning
      %   
      %   Input:
      %   - X: stimulus matrix [nTimePoints x nSpatialDims]
      %
      %   Output:
      %   - XPadded: padded stimulus matrix [(nTimePoints + nLags-1) x nSpatialDims]
      %
      %   This ensures all original time points are preserved in filter2 'valid' output.
      %   Used during training and prediction to maintain full data coverage.
      %
      %   Example:
      %       XPad = model.padStimulus(stimulus);

      XPadded = [zeros(obj.NLags-1, size(X, 2)); X];
    end

  end
  
end