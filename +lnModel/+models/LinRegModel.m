classdef LinRegModel < lnModel.models.BaseModel
% LINREGMODEL Linear regression model for LN framework
%
% This model implements linear regression with identity link function.
% Uses closed-form least squares solution for parameter estimation.

  properties (Constant)
    MODEL_NAME = 'linreg'
  end
  
  properties
    regC                           % Regularization parameter
  end
  
  methods
    
    function obj = LinRegModel()
      % LINREGMODEL Constructor for linear regression model
      %   LINREGMODEL() creates model with default regularization parameter
      %   
      %   Sets default regularization strength to 1e0. Uses identity link
      %   function and closed-form least squares solution for parameter estimation.
      %
      %   Example:
      %       model = lnModel.models.LinRegModel()
      %
      %   See also: linkFunction, invLinkFunction, getEstimationMethod
      
      % Constants
      DEFAULT_REGC = 1e0;            % Default regularization strength (dimensionless)
      
      % Main logic - initialize parameters
      obj.regC = DEFAULT_REGC;
    end
    
    function method = getEstimationMethod(obj)
      % Return closed-form least squares solver for linear regression
      method = lnModel.models.optimization.LeastSquares(obj);
    end
    
    function z = linkFunction(obj, y)
      % Transform from response domain y to linear predictor z
      % Identity link: z = y
      z = y;
    end
    
    function y = invLinkFunction(obj, z)
      % Transform from linear predictor z to response domain y
      % Inverse of identity link: y = z
      y = z;
    end
    
    
    function objVal = computeObjective(obj, X, y, zBaseline, receptiveField, includeRegularization)
      % Compute objective function with optional regularization
      %
      % Implements ridge regression objective with optional penalty terms.
      %
      % Inputs:
      %   includeRegularization - logical flag, defaults to true if not provided
      
      if nargin < 6
          includeRegularization = true;
      end
      
      % Core similarity computation (works for any filter structure)
      z = receptiveField.computeSimilarity(X, zBaseline);
      
      % Mean squared error data fitting term
      if includeRegularization
          % Full objective with regC multiplier (for training)
          objVal = obj.regC * sum((y - z).^2);
          
          % Add regularization penalty
          objVal = objVal + receptiveField.computeRegularizationPenalty();
      else
          % Pure mean squared error without regC multiplier or regularization (for CV scoring)
          objVal = sum((y - z).^2);
      end
    end
    
    
  end
  
end