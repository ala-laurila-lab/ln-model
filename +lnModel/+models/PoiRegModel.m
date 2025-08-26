classdef PoiRegModel < lnModel.models.BaseModel
% POIREGMODEL Standard Poisson GLM model for LN framework
%
% This model implements the standard Poisson generalized linear model
% with log link function: z = log(y) and y = exp(z)

    properties (Constant)
        MODEL_NAME = 'poireg'
        Y_MIN = 1e-4                 % Minimum response value for numerical stability
    end
    
    properties
        regC                         % Regularization parameter
    end
    
    methods
        
        function obj = PoiRegModel()
            % POIREGMODEL Constructor for standard Poisson GLM model
            %   POIREGMODEL() creates model with default regularization parameter
            %   
            %   Sets default regularization strength to 1e0. Uses standard
            %   Poisson GLM with log link function: z = log(y) and y = exp(z).
            %
            %   Example:
            %       model = lnModel.models.PoiRegModel()
            %
            %   See also: linkFunction, invLinkFunction, getEstimationMethod
            
            % Constants
            DEFAULT_REGC = 1e0;          % Default regularization strength (dimensionless)
            
            % Main logic - initialize parameters
            obj.regC = DEFAULT_REGC;
        end
        
        function method = getEstimationMethod(obj)
            % Return Newton's method solver for Poisson regression
            method = lnModel.models.optimization.NewtonMethod(obj);
        end
        
        function z = linkFunction(obj, y)
            % Transform from response domain y to linear predictor z
            % Standard log link: z = log(y)
            
            % Handle numerical stability - replace small values
            y = max(y, obj.Y_MIN);
            
            z = log(y);
        end
        
        function y = invLinkFunction(obj, z)
            % Transform from linear predictor z to response domain y
            % Standard exponential link: y = exp(z)
            y = exp(z);
        end
        
        
        function objVal = computeObjective(obj, X, y, zBaseline, receptiveField, includeRegularization)
            % Compute objective function with optional regularization
            %
            % Implements Poisson GLM negative log-likelihood with optional penalty terms.
            %
            % Inputs:
            %   includeRegularization - logical flag, defaults to true if not provided
            
            if nargin < 6
                includeRegularization = true;
            end
            
            % Core similarity computation (works for any filter structure)
            z = receptiveField.computeSimilarity(X, zBaseline);
            
            % Poisson negative log-likelihood data fitting term
            if includeRegularization
                % Full objective with regC multiplier (for training)
                objVal = obj.regC * sum(-y.*z + exp(z));
                
                % Add regularization penalty
                objVal = objVal + receptiveField.computeRegularizationPenalty();
            else
                % Pure negative log-likelihood without regC multiplier or regularization (for CV scoring)
                objVal = sum(-y.*z + exp(z));
            end
        end
        
        function objVal = computeObjectiveSingle(obj, y, z, w, gamma)
            % Compute objective function for single subproblem
            % Standard Poisson negative log-likelihood: -sum(y*z - exp(z))
            
            objVal = obj.regC * sum(-y.*z + exp(z)) + 0.5 * w' * (gamma'*gamma) * w;
        end
        
        function grad = computeGradient(obj, X, y, z, w, gamma)
            % Compute gradient for optimization
            % Standard Poisson gradient: X' * (exp(z) - y)
            
            grad = obj.regC * X' * (exp(z) - y) + gamma'*gamma*w;
        end
        
        function hess = computeHessian(obj, X, y, z, gamma)
            % Compute Hessian for Newton's method
            % Standard Poisson Hessian: X' * diag(exp(z)) * X
            
            n = size(X, 2);
            expZ = exp(z);
            hess = obj.regC*(X'*(repmat(expZ, [1, n]).*X)) + gamma'*gamma;
        end
        
    end
    
end