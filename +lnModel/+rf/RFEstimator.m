classdef RFEstimator < handle
% RFESTIMATOR Estimates receptive field parameters using alternating optimization
%
% This class implements the alternating minimization algorithm used to fit
% separable receptive field models. It coordinates between temporal and spatial
% subproblem optimization while maintaining convergence monitoring and debugging.

  properties (Constant)
    CONVERGENCE_TOL = 1e-5  % Relative tolerance for alternating minimization
    MAX_ITERATIONS = 1000   % Maximum iterations for alternating minimization
  end
  
  properties
    DebugLevel         % Debug output level (0=none, 1=objectives, 2=objectives+gradients)
  end
  
  methods
    
    function obj = RFEstimator(debugLevel)
      % RFESTIMATOR Constructor for receptive field estimator
      %   RFESTIMATOR() creates estimator with default debug level
      %   
      %   RFESTIMATOR(DEBUGLEVEL) creates estimator with specified debug level:
      %   - DEBUGLEVEL: debug output level (0=none, 1=objectives, 2=objectives+gradients)
      %
      %   The estimator implements alternating minimization algorithm to fit
      %   separable receptive field models with convergence monitoring.
      %
      %   Example:
      %       estimator = lnModel.rf.RFEstimator(1)
      %
      %   See also: estimate
      
      % Input parsing
      p = inputParser;
      addOptional(p, 'debugLevel', 0, @(x) isnumeric(x) && isscalar(x));
      if nargin < 1
          parse(p);
      else
          parse(p, debugLevel);
      end
      
      % Constants
      DEFAULT_DEBUG_LEVEL = 0;         % Default debug level (no output)
      
      % Main logic - initialize estimator
      obj.DebugLevel = p.Results.debugLevel;
    end
    
    function objFunVal = estimate(obj, X, y, zBaseline, modelType, receptiveField)
      % Main alternating optimization loop for receptive field estimation
      %
      % Inputs:
      %   X - Design matrix [n x p]
      %   y - Response vector [n x 1]
      %   zBaseline - Baseline offset [n x 1]
      %   modelType - LN model type implementation
      %   receptiveField - Receptive field component
      %
      % Output:
      %   objFunVal - Final objective function value
      
      iteration = 1;
      converged = false;
      
      % Compute initial objective using simplified interface (with regularization for training)
      objFunVal = modelType.computeObjective(X, y, zBaseline, receptiveField, true);
      
      obj.logOptimizationStart(objFunVal);
      
      while ~converged && iteration <= obj.MAX_ITERATIONS
        objFunValOld = objFunVal;
        
        % Solve temporal subproblem
        obj.solveTemporalSubproblem(X, y, zBaseline, modelType, receptiveField);
        
        % Solve spatial subproblem
        obj.solveSpatialSubproblem(X, y, zBaseline, modelType, receptiveField);
        
        % Compute new objective and check convergence (with regularization for training)
        objFunVal = modelType.computeObjective(X, y, zBaseline, receptiveField, true);
        
        [converged, diff] = obj.checkConvergence(objFunVal, objFunValOld);
        obj.logIteration(iteration, objFunVal, diff);
        
        iteration = iteration + 1;
      end
      
      obj.logOptimizationEnd(converged, iteration - 1);
    end
    
  end
  
  methods (Access = private)
    
    function solveTemporalSubproblem(obj, X, y, zBaseline, modelType, receptiveField)
      % Solve temporal filter subproblem (first component)
      
      % Prepare design matrix for temporal subproblem
      filters = receptiveField.getSeparableFilters();
      xVector = X * filters{2};
      
      if receptiveField.FixedBaseline
        XTmp = zeros(numel(y), receptiveField.NLags);
      else
        XTmp = ones(numel(y), receptiveField.NLags + 1);
      end
      
      for lag = 1:receptiveField.NLags
        XTmp(:, lag) = xVector(lag:end-receptiveField.NLags+lag);
      end
      
      % Get initial parameters
      [w0, gamma] = receptiveField.initializeParams(1);
      
      % Get estimation method and solve subproblem
      method = modelType.getEstimationMethod();
      solution = method.estimate(XTmp, y, zBaseline, w0, gamma, obj.DebugLevel);
      
      % Update receptive field
      receptiveField.updateFromSolution(solution, 1);
    end
    
    function solveSpatialSubproblem(obj, X, y, zBaseline, modelType, receptiveField)
      % Solve spatial filter subproblem (second component)
      
      % Prepare design matrix for spatial subproblem
      filters = receptiveField.getSeparableFilters();
      XTmp = filter2(filters{1}, X, 'valid');
      
      if ~receptiveField.FixedBaseline
        XTmp = [XTmp, ones(size(XTmp, 1), 1)];
      end
      
      % Get initial parameters
      [w0, gamma] = receptiveField.initializeParams(2);
      
      % Get estimation method and solve subproblem
      method = modelType.getEstimationMethod();
      solution = method.estimate(XTmp, y, zBaseline, w0, gamma, obj.DebugLevel);
      
      % Update receptive field
      receptiveField.updateFromSolution(solution, 2);
    end
    
    function [converged, diff] = checkConvergence(obj, objFunVal, objFunValOld)
      % Check convergence based on relative change in objective
      
      diff = objFunVal - objFunValOld;
      relativeDiff = diff / abs(objFunValOld);
      
      converged = (-obj.CONVERGENCE_TOL < relativeDiff && relativeDiff <= 0);
      
      % Warning for objective function increase
      if diff > 0
        fprintf('RFEstimator: WARNING - Objective function increased by %.2e\n', diff);
      end
    end
    
    function logOptimizationStart(obj, objFunVal)
      % Log start of optimization
      if obj.DebugLevel >= 1
        fprintf('RFEstimator: Starting alternating minimization, initial objective = %.6e\n', objFunVal);
      end
    end
    
    function logIteration(obj, iteration, objFunVal, diff)
      % Log iteration information
      if obj.DebugLevel >= 1
        fprintf('RFEstimator: Iteration %d, objective = %.6e, change = %.2e\n', ...
                iteration, objFunVal, diff);
      end
    end
    
    function logOptimizationEnd(obj, converged, nIterations)
      % Log optimization completion
      if obj.DebugLevel >= 1
        if converged
          fprintf('RFEstimator: Converged after %d iterations\n', nIterations);
        else
          fprintf('RFEstimator: Terminated after maximum %d iterations\n', nIterations);
        end
      end
    end
    
  end
  
end