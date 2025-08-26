classdef NewtonMethod < handle
% NEWTONMETHOD Newton's method optimization for nonlinear models
%
% Self-contained Newton's method implementation with backtracking line search,
% gradient validation, and comprehensive debugging capabilities.

  properties
    ModelType  % Reference to the model type
  end
  
  properties (Constant)
    NEWTON_CONVERGENCE_TOL = 1e-4    % Relative tolerance for convergence
    NEWTON_MAX_ITERATIONS = 100      % Maximum Newton iterations
    HESSIAN_COND_THRESHOLD = 1e10    % Condition number threshold
  end
  
  methods
    function obj = NewtonMethod(modelType)
      % NEWTONMETHOD Constructor for Newton's method optimizer
      %   NEWTONMETHOD(MODELTYPE) creates Newton optimizer for specified model
      %   
      %   Input:
      %   - MODELTYPE: model instance that provides objective/gradient/hessian methods
      %
      %   Creates self-contained Newton's method implementation with backtracking
      %   line search, gradient validation, and comprehensive debugging capabilities.
      %
      %   Example:
      %       optimizer = lnModel.models.optimization.NewtonMethod(model)
      %
      %   See also: estimate
      
      % Input parsing
      p = inputParser;
      addRequired(p, 'modelType', @(x) isa(x, 'lnModel.models.BaseModel'));
      parse(p, modelType);
      
      % Main logic - initialize optimizer
      obj.ModelType = p.Results.modelType;
    end
    
    function w = estimate(obj, X, y, zBaseline, w0, gamma, debugLevel)
      % Estimate parameters using Newton's method with backtracking line search
      %
      % Inputs:
      %   X - Design matrix [n x p]
      %   y - Response vector [n x 1]
      %   zBaseline - Baseline offset [n x 1] 
      %   w0 - Initial parameter guess [p x 1]
      %   gamma - Regularization matrix [r x p]
      %   debugLevel - Debug output level (0=none, 1=basic, 2=validation, 3=detailed)
      %
      % Output:
      %   w - Estimated parameter vector [p x 1]
      
      % Initialize state variables
      w = w0;
      z = X * w + zBaseline;
      
      % Create objective function handle for current problem
      objFunSingle = @(w_tmp) obj.ModelType.computeObjectiveSingle(y, X*w_tmp + zBaseline, w_tmp, gamma);
      negLogLik = objFunSingle(w);
      
      % Debug output: initial objective value
      if debugLevel >= 3
        obj.printInitialObjective(negLogLik);
      end
      
      % Main optimization loop
      converged = false;
      nIterations = 1;
      negLogLikOld = negLogLik;
      
      while ~converged
        % Compute derivatives
        gradient = obj.ModelType.computeGradient(X, y, z, w, gamma);
        hessian = obj.ModelType.computeHessian(X, y, z, gamma);
        
        % Debug: validate numerical gradients
        if debugLevel >= 2 && nIterations == 1
          obj.validateGradients(objFunSingle, w, gradient);
        end
        
        % Check Hessian condition
        if obj.checkHessianCondition(hessian, nIterations)
          converged = true;
          continue;
        end
        
        % Newton step with backtracking line search
        [w, negLogLik] = obj.backtrackingLineSearch(X, y, zBaseline, w, gradient, hessian, objFunSingle, negLogLik);
        z = X * w + zBaseline;
        
        % Check convergence
        [converged, diff] = obj.checkConvergence(negLogLik, negLogLikOld, nIterations);
        
        % Debug output: iteration information
        if debugLevel >= 3
          obj.printIterationInfo(nIterations, negLogLik, diff);
        end
        
        % Update for next iteration
        negLogLikOld = negLogLik;
        nIterations = nIterations + 1;
      end
      
      if debugLevel >= 1
        if nIterations-1 < obj.NEWTON_MAX_ITERATIONS
          fprintf('NewtonMethod: Converged after %d iterations\n', nIterations-1);
        else
          fprintf('NewtonMethod: Terminated after maximum %d iterations\n', obj.NEWTON_MAX_ITERATIONS);
        end
      end
    end
  end
  
  methods (Access = private)
    
    function [w_new, objVal_new] = backtrackingLineSearch(obj, X, y, zBaseline, w, gradient, hessian, objFun, objVal)
      % Backtracking line search for Newton step
      
      delta = hessian \ gradient;
      eta = 1.0;  % Initial step size
      increasing = true;
      
      while increasing
        % Trial step
        w_trial = w - eta * delta;
        objVal_trial = objFun(w_trial);
        
        % Accept step if objective decreases
        if objVal_trial <= objVal
          w_new = w_trial;
          objVal_new = objVal_trial;
          increasing = false;
        else
          % Backtrack: reduce step size
          eta = eta * 0.5;
          if eta < 1e-16
            % Step size too small, accept current point
            w_new = w;
            objVal_new = objVal;
            increasing = false;
          end
        end
      end
    end
    
    function [converged, diff] = checkConvergence(obj, objVal, objValOld, iteration)
      % Check convergence based on relative change in objective
      
      if iteration == 1
        converged = false;
        diff = 0;
        return;
      end
      
      diff = objVal - objValOld;
      relativeDiff = diff / abs(objValOld);
      
      converged = (-obj.NEWTON_CONVERGENCE_TOL < relativeDiff && relativeDiff <= 0);
      
      % Warning for objective function increase
      if diff > 0
        fprintf('NewtonMethod: WARNING - Objective function increased by %.2e\n', diff);
      end
      
      % Check maximum iterations
      if iteration >= obj.NEWTON_MAX_ITERATIONS
        fprintf('NewtonMethod: Terminated due to maximum iterations (%d) reached. Final relative change: %.2e\n', ...
                obj.NEWTON_MAX_ITERATIONS, relativeDiff);
        converged = true;
      end
    end
    
    function illConditioned = checkHessianCondition(obj, hessian, iteration)
      % Check if Hessian matrix is ill-conditioned
      
      hessCond = cond(hessian);
      illConditioned = hessCond > obj.HESSIAN_COND_THRESHOLD;
      
      if illConditioned
        fprintf('NewtonMethod: Terminated due to ill-conditioned Hessian (cond=%.2e > %.0e) at iteration %d\n', ...
                hessCond, obj.HESSIAN_COND_THRESHOLD, iteration);
      end
    end
    
    function validateGradients(obj, objFun, w, analytical)
      % Validate analytical gradients against numerical approximation
      
      h = 1e-8;  % Finite difference step size
      numerical = zeros(size(analytical));
      
      for i = 1:length(w)
        w_plus = w;
        w_minus = w;
        w_plus(i) = w_plus(i) + h;
        w_minus(i) = w_minus(i) - h;
        
        numerical(i) = (objFun(w_plus) - objFun(w_minus)) / (2*h);
      end
      
      % Compute error metrics
      gradError = abs(analytical - numerical);
      maxError = max(gradError);
      meanError = mean(gradError);
      
      % Relative errors (avoid division by zero)
      denominator = max(abs(analytical), abs(numerical));
      nonZeroMask = denominator > eps;
      
      relativeError = zeros(size(gradError));
      relativeError(nonZeroMask) = gradError(nonZeroMask) ./ denominator(nonZeroMask);
      maxRelError = max(relativeError);
      
      fprintf('NewtonMethod: Gradient validation:\n');
      fprintf('  Max absolute error: %.2e, Mean error: %.2e\n', maxError, meanError);
      fprintf('  Max relative error: %.2e\n', maxRelError);
      
      % Error if validation fails badly
      if maxRelError > 1e-4
        error('NewtonMethod: Gradient validation failed with relative error %.2e > 1e-4', maxRelError);
      end
    end
    
    function printInitialObjective(obj, objVal)
      % Print initial objective value
      fprintf('NewtonMethod: Starting optimization, initial objective = %.6e\n', objVal);
    end
    
    function printIterationInfo(obj, iteration, objVal, diff)
      % Print iteration information
      fprintf('NewtonMethod: Iteration %d, objective = %.6e, change = %.2e\n', ...
              iteration, objVal, diff);
    end
    
  end
  
end