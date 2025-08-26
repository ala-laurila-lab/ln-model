classdef LogRegModel < lnModel.models.BaseModel
% LOGREGMODEL Logistic regression model for LN framework
%
% This model implements weighted logistic regression adapted for neural spike count data.
% It treats spike counts by weighting each time bin by the number of spikes,
% adapting binary logistic regression to handle count data.

  properties (Constant)
    MODEL_NAME = 'logreg'
  end
  
  properties
    regC                           % Regularization parameter
  end
  
  methods
    
    function obj = LogRegModel()
        % LOGREGMODEL Constructor for logistic regression model
        %   LOGREGMODEL() creates model with default regularization parameter
        %   
        %   Sets default regularization strength to 1e0. Uses weighted logistic
        %   regression adapted for neural spike count data by treating spike counts
        %   as weighted binary classification problems.
        %
        %   Example:
        %       model = lnModel.models.LogRegModel()
        %
        %   See also: linkFunction, invLinkFunction, getEstimationMethod
        
        % Constants
        DEFAULT_REGC = 1e0;          % Default regularization strength (dimensionless)
        
        % Main logic - initialize parameters
        obj.regC = DEFAULT_REGC;
    end
    
    function method = getEstimationMethod(obj)
        % Return Newton's method solver for logistic regression
        method = lnModel.models.optimization.NewtonMethod(obj);
    end
    
    function z = linkFunction(obj, y)
      % Transform from response domain y to linear predictor z
      % Logit link: z = log(p/(1-p)) where p is probability
      % For spike count data, we treat y as binary (spike/no spike)
      % and add small epsilon to avoid log(0)
      
      eps = 1e-10;
      p = max(min(y, 1-eps), eps);  % Clamp to valid probability range
      z = log(p./(1-p));
    end
    
    function y = invLinkFunction(obj, z)
      % Transform from linear predictor z to response domain y
      % Inverse logit (sigmoid): y = 1/(1+exp(-z))
      y = 1./(1+exp(-z));
    end
    
    
    function objVal = computeObjective(obj, X, y, zBaseline, receptiveField, includeRegularization)
      % Compute objective function with optional regularization
      %
      % Implements weighted logistic regression negative log-likelihood with optional penalty terms.
      %
      % Inputs:
      %   includeRegularization - logical flag, defaults to true if not provided
      
      if nargin < 6
          includeRegularization = true;
      end
      
      % Core similarity computation (works for any filter structure)
      z = receptiveField.computeSimilarity(X, zBaseline);
      
      % Weight and sign encoding for spike count data in binary classification framework
      [beta, ySign] = obj.encodeSpikeCounts(y);
      
      % Weighted logistic negative log-likelihood data fitting term
      if includeRegularization
          % Full objective with regC multiplier (for training)
          objVal = obj.regC * sum(beta .* log(1 + exp(-z .* ySign)));
          
          % Add regularization penalty
          objVal = objVal + receptiveField.computeRegularizationPenalty();
      else
          % Pure negative log-likelihood without regC multiplier or regularization (for CV scoring)
          objVal = sum(beta .* log(1 + exp(-z .* ySign)));
      end
    end
    
    function objVal = computeObjectiveSingle(obj, y, z, w, gamma)
      % Compute objective function for single subproblem
      
      [beta, ySign] = obj.encodeSpikeCounts(y);
      objVal = obj.regC * sum(beta .* log(1 + exp(-z .* ySign))) + 0.5 * w' * (gamma'*gamma) * w;
    end
    
    function grad = computeGradient(obj, X, y, z, w, gamma)
      % Compute gradient for optimization
      
      [beta, ySign] = obj.encodeSpikeCounts(y);
      tmp = 1./(1 + exp(-z.*ySign));
      grad = obj.regC*X'*(beta.*(tmp-1).*ySign) + gamma'*gamma*w;
    end
    
    function hess = computeHessian(obj, X, y, z, gamma)
      % Compute Hessian for Newton's method
      
      n = size(X, 2);
      [beta, ySign] = obj.encodeSpikeCounts(y);
      
      tmp1 = 1./(1 + exp(-z.*ySign));
      tmp2 = beta.*tmp1.*(1-tmp1);
      
      hess = obj.regC*(X'*(repmat(tmp2, [1, n]).*X)) + gamma'*gamma;
    end
    
  end
  
  methods (Access = private)
    
    function [beta, ySign] = encodeSpikeCounts(obj, y)
      % Encode spike count data for weighted binary classification
      %
      % Since neural data contains spike counts (not just 0/1), we weight each bin
      % by the number of spikes to give more influence to bins with many spikes.
      % This adapts logistic regression (designed for binary data) to count data.
      %
      % Inputs:
      %   y - spike count vector
      %
      % Outputs:
      %   beta - weight vector (1 for zero-spike bins, spike count for others)
      %   ySign - binary classification labels (-1 for no spikes, +1 for spikes)
      
      beta = ones(size(y));           % Default weight = 1 for zero-spike bins
      beta(y>0) = y(y>0);            % Weight = spike count for bins with spikes
      ySign = -ones(size(y));         % Treat zero-spike bins as negative class (-1)
      ySign(y>0) = 1;                % Treat spike bins as positive class (+1)
    end
    
  end
  
end