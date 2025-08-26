classdef PoiRegLinModel < lnModel.models.BaseModel
% POIREGLINMODEL Adaptive link Poisson model for LN framework
%
% This model implements an adaptive link function that transitions between
% log and linear regimes based on the parameter k. It provides smooth
% transitions for neural response modeling with both small and large firing rates.

  properties (Constant)
    MODEL_NAME = 'poireglin'
    Y_MIN = 1e-4                     % Minimum response value for numerical stability
  end
    
  properties
    k                                % Model-specific parameter
    regC                             % Regularization parameter
  end
    
  methods
    function obj = PoiRegLinModel()
      % POIREGLINMODEL Constructor for adaptive link Poisson model
      %   POIREGLINMODEL() creates model with default parameters
      %   
      %   Sets default parameter values:
      %   - k: adaptive link parameter (default: 1.0)
      %   - regC: regularization strength (default: 1e0)
      %
      %   The adaptive link function transitions between log and linear regimes
      %   based on the parameter k, providing smooth modeling for both small
      %   and large firing rates.
      %
      %   Example:
      %       model = lnModel.models.PoiRegLinModel()
      %
      %   See also: linkFunction, invLinkFunction, getEstimationMethod
      
      % Constants
      DEFAULT_K = 1;                   % Default adaptive link parameter (dimensionless)
      DEFAULT_REGC = 1e0;              % Default regularization strength (dimensionless)
      
      % Main logic - initialize parameters
      obj.k = DEFAULT_K;
      obj.regC = DEFAULT_REGC;
    end
    
    function method = getEstimationMethod(obj)
      % Return Newton's method solver for adaptive link Poisson regression
      method = lnModel.models.optimization.NewtonMethod(obj);
    end
        
    function z = linkFunction(obj, y)
      % Transform from response domain y to linear predictor z
      % Uses adaptive link function
      
      % Handle numerical stability - replace small values
      y = max(y, obj.Y_MIN);
      
      z = (log(y)+log(obj.k)).*(y<1/obj.k) + (y*obj.k-1).*(y>=1/obj.k);
    end
        
    function y = invLinkFunction(obj, z)
      % Transform from linear predictor z to response domain y
      % Inverse of adaptive link function that transitions from exponential to linear
      y = exp(z)/obj.k.*(z<0) + ((z+1)/obj.k).*(z>=0);
    end
        
        
        function objVal = computeObjective(obj, X, y, zBaseline, receptiveField, includeRegularization)
            % Compute objective function with optional regularization
            %
            % Implements adaptive negative log-likelihood with optional penalty terms.
            % Link function transitions between exponential (z<0) and linear (z>=0) regimes.
            %
            % Inputs:
            %   includeRegularization - logical flag, defaults to true if not provided
            
            if nargin < 6
                includeRegularization = true;
            end
            
            % Core similarity computation (works for any filter structure)
            z = receptiveField.computeSimilarity(X, zBaseline);
            
            % Adaptive negative log-likelihood data fitting term
            if includeRegularization
                % Full objective with regC multiplier (for training)
                objVal = obj.regC * sum( exp(z(z<0))/obj.k - y(z<0).*z(z<0) + y(z<0)*log(obj.k) ) + ...
                            obj.regC * sum( (z(z>=0)+1)/obj.k - y(z>=0).*log(z(z>=0)+1) + y(z>=0)*log(obj.k) );
                
                % Add regularization penalty
                objVal = objVal + receptiveField.computeRegularizationPenalty();
            else
                % Pure negative log-likelihood without regC multiplier or regularization (for CV scoring)
                objVal = sum( exp(z(z<0))/obj.k - y(z<0).*z(z<0) + y(z<0)*log(obj.k) ) + ...
                         sum( (z(z>=0)+1)/obj.k - y(z>=0).*log(z(z>=0)+1) + y(z>=0)*log(obj.k) );
            end
        end
        
        function objVal = computeObjectiveSingle(obj, y, z, w, gamma)
            % Compute objective function for single subproblem
            
            objVal = obj.regC * sum( exp(z(z<0))/obj.k - y(z<0).*z(z<0) + y(z<0)*log(obj.k) ) + ...
                        obj.regC * sum( (z(z>=0)+1)/obj.k - y(z>=0).*log(z(z>=0)+1) + y(z>=0)*log(obj.k) ) + ...
                        0.5 * w' * (gamma'*gamma) * w;
        end
        
        function grad = computeGradient(obj, X, y, z, w, gamma)
            % Compute gradient for optimization
            
            grad = obj.regC * X((z<0), :)' * (exp(z(z<0))/obj.k - y(z<0)) + ...
                   obj.regC * X((z>=0), :)' * (1/obj.k-y(z>=0) ./ (z(z>=0)+1)) + ...
                   gamma'*gamma*w;
        end
        
        function hess = computeHessian(obj, X, y, z, gamma)
            % Compute Hessian for Newton's method
            
            n = size(X, 2);
            tmp = zeros(numel(y), 1);
            tmp(z<0) = exp(z(z<0))/obj.k;
            tmp(z>=0) = y(z>=0)./(z(z>=0)+1).^2;
            hess = obj.regC*(X'*(repmat(tmp, [1, n]).*X)) + gamma'*gamma;
        end
        
  end
end