function y = generateSyntheticData(X, receptiveField, modelType, nReps)
  % GENERATESYNTHETICDATA Generate synthetic neural responses from stimulus and receptive field
  %   Y = GENERATESYNTHETICDATA(X, RF, MODELTYPE, NREPS) generates synthetic responses
  %
  %   Y = GENERATESYNTHETICDATA(X, RF, MODELTYPE, NREPS) generates responses:
  %   - X: stimulus matrix [nTimePoints x nSpatialDims]
  %   - RF: ReceptiveField instance with configured filters
  %   - MODELTYPE: 'poireglin', 'poireg', 'linreg', or 'logreg'
  %   - NREPS: number of repetitions for noise generation
  %
  %   Applies receptive field to stimulus, transforms through link function,
  %   and adds appropriate noise based on model type. Uses baseline = 0.
  %
  %   Example:
  %       y = generateSyntheticData(stimulus, rf, 'poireg', 10)
  %
  %   See also: lnModel.datagen.stimulus.whiteNoise

  % Input parsing
  p = inputParser;
  addRequired(p, 'X', @(x) isnumeric(x) && ismatrix(x));
  addRequired(p, 'receptiveField', @(x) isa(x, 'lnModel.rf.ReceptiveField'));
  addRequired(p, 'modelType', @(x) ischar(x) || isstring(x));
  addRequired(p, 'nReps', @(x) isscalar(x) && x > 0);
  parse(p, X, receptiveField, modelType, nReps);
  
  % Main logic - generate synthetic responses
  validTypes = {'poireglin', 'poireg', 'linreg', 'logreg'};
  if ~ismember(modelType, validTypes)
    error('modelType must be one of: %s', strjoin(validTypes, ', '));
  end
  
  linearResponse = computeLinearResponse(X, receptiveField, 0);
  firingRate = applyLinkFunction(linearResponse, modelType);
  y = addNoise(firingRate, modelType, nReps);
end

function linearResponse = computeLinearResponse(X, receptiveField, baseline)
  % Compute linear response using ReceptiveField component
  
  % Extract single repetition for convolution
  nLags = receptiveField.NLags;
  nTimePoints = size(X, 1);
  while mod(nTimePoints, 1) == 0 && nTimePoints > nLags
    if mod(size(X, 1), nTimePoints) == 0
      break;
    end
    nTimePoints = nTimePoints - 1;
  end
  
  X_single = X(1:nTimePoints, :);
  
  % Pad stimulus for convolution
  X_padded = [zeros(nLags-1, size(X_single, 2)); X_single];
  
  % Use ReceptiveField component to compute similarity
  linearResponse = receptiveField.computeSimilarity(X_padded, baseline);

end

function firingRate = applyLinkFunction(linearResponse, modelType)
  % Apply model-specific inverse link function
  
  switch modelType
    case 'poireglin'
      model = lnModel.models.PoiRegLinModel();
      firingRate = model.invLinkFunction(linearResponse);
      
    case 'poireg'
      model = lnModel.models.PoiRegModel();
      firingRate = model.invLinkFunction(linearResponse);
      
    case 'linreg'
      model = lnModel.models.LinRegModel();
      firingRate = model.invLinkFunction(linearResponse);
      
    case 'logreg'
      model = lnModel.models.LogRegModel();
      firingRate = model.invLinkFunction(linearResponse);
  end

end

function y = addNoise(firingRate, modelType, nReps)
  % Add appropriate noise based on model type
  
  % Constants
  LINREG_NOISE_STD = 0.5;          % Standard deviation for linear regression noise
  
  % Main logic - add model-specific noise
  nTimePoints = length(firingRate);
  y = zeros(nTimePoints, nReps);
  
  switch modelType
    case {'poireglin', 'poireg'}
      for rep = 1:nReps
        y(:, rep) = poissrnd(firingRate);
      end
      
    case 'linreg'
      for rep = 1:nReps
        y(:, rep) = firingRate + LINREG_NOISE_STD * randn(nTimePoints, 1);
      end
      
    case 'logreg'
      for rep = 1:nReps
        y(:, rep) = binornd(1, firingRate);
      end
      
    otherwise
      error('Unknown model type: %s', modelType);
  end
end
