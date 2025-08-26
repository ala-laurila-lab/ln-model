function X = whiteNoise(matrixSize, stimulusStd, varargin)
  % WHITENOISE Generate white noise stimulus matrix
  %   X = WHITENOISE(MATRIXSIZE, STD) generates white noise with specified dimensions and standard deviation
  %
  %   X = WHITENOISE(MATRIXSIZE, STD, 'seed', VALUE) generates stimulus:
  %   - MATRIXSIZE: [nRows, nCols] or scalar for square stimulus
  %   - STD: standard deviation of Gaussian noise
  %   - 'seed': random seed for reproducibility (default: 42)
  %
  %   Generates zero-mean Gaussian white noise stimulus for neural
  %   response modeling and receptive field estimation.
  %
  %   Example:
  %       stimulus = whiteNoise([1000, 30], 0.2)
  %       stimulus = whiteNoise(100, 1.0, 'seed', 123)
  %
  %   See also: generateSyntheticData

  % Input parsing
  p = inputParser;
  addRequired(p, 'matrixSize', @(x) isnumeric(x) && all(x > 0));
  addRequired(p, 'stimulusStd', @(x) isscalar(x) && x > 0);
  addParameter(p, 'seed', 42, @(x) isempty(x) || (isscalar(x) && isnumeric(x)));
  parse(p, matrixSize, stimulusStd, varargin{:});
  
  % Main logic - generate white noise stimulus
  seedValue = p.Results.seed;
  
  if ~isempty(seedValue)
    rng(seedValue);
  end
  
  if isscalar(matrixSize)
    matrixSize = [matrixSize, 1];
  end
  
  X = stimulusStd * randn(matrixSize(1), matrixSize(2));
end