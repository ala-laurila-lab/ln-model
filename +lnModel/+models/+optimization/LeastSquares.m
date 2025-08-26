classdef LeastSquares < handle
% LEASTSQUARES Closed-form least squares optimization for linear models
%
% Provides direct closed-form solution for linear regression problems
% using the normal equation: w = (X'*X + lambda*I) \ (X'*y)

  properties
    ModelType  % Reference to the model type
  end
  
  methods
    function obj = LeastSquares(modelType)
      % LEASTSQUARES Constructor for closed-form least squares optimizer
      %   LEASTSQUARES(MODELTYPE) creates least squares optimizer for specified model
      %   
      %   Input:
      %   - MODELTYPE: model instance that uses this optimization method
      %
      %   Provides direct closed-form solution for linear regression problems
      %   using the normal equation: w = (X'*X + lambda*I) \ (X'*y).
      %
      %   Example:
      %       optimizer = lnModel.models.optimization.LeastSquares(model)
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
      % Estimate parameters using closed-form least squares solution
      %
      % Inputs:
      %   X - Design matrix [n x p]
      %   y - Response vector [n x 1] 
      %   zBaseline - Baseline offset [n x 1]
      %   w0 - Initial parameter guess [p x 1] (not used for closed-form)
      %   gamma - Regularization matrix [r x p]
      %   debugLevel - Debug output level (0=none, 1=basic, 2+=detailed)
      %
      % Output:
      %   w - Estimated parameter vector [p x 1]
      
      if debugLevel >= 1
        fprintf('LeastSquares: Computing closed-form solution\n');
      end
      
      % Compute regularization matrix with model's regC parameter
      lambda = 1/2/obj.ModelType.regC * (gamma' * gamma);
      
      % Adjust response for baseline
      yAdjusted = y - zBaseline;
      
      % Closed-form solution: w = (X'*X + lambda) \ (X'*y)
      w = (X'*X + lambda) \ (X'*yAdjusted);
      
      if debugLevel >= 1
        residual = norm(X*w + zBaseline - y);
        fprintf('LeastSquares: Solution computed, residual norm = %.6e\n', residual);
      end
    end
  end
  
end