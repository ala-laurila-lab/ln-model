classdef ReceptiveField < handle
% RECEPTIVEFIELD Manages receptive field computations for any filter structure in LN models
%
% This class encapsulates receptive field state and core operations:
%   - Similarity computation between filters and inputs (core operation)
%   - Support for separable, full, and intermediate rank filter structures  
%   - Bias term and baseline handling
%   - Regularization matrices and penalties
%   - Filter initialization, updates, and normalization

    properties
        SeparableFilters    % Cell array of separable filter components
        Filter             % Combined non-separable filter (computed from separable ones)
        Bias               % Learned bias term
        Regularization     % Regularization parameters and matrices
        FixedBaseline      % Whether baseline is fixed (no bias optimization)
        NLags              % Number of temporal lags
    end
    
    methods
        
        function obj = ReceptiveField(nLags, fixedBaseline)
            % RECEPTIVEFIELD Constructor for receptive field manager
            %   RECEPTIVEFIELD(NLAGS) creates receptive field with specified temporal lags
            %   
            %   RECEPTIVEFIELD(NLAGS, FIXEDBASELINE) creates receptive field with baseline setting:
            %   - NLAGS: number of temporal lags for receptive field
            %   - FIXEDBASELINE: whether baseline is fixed (default: false)
            %
            %   Manages receptive field state and operations including similarity
            %   computation, regularization, and filter normalization for LN models.
            %
            %   Example:
            %       rf = lnModel.rf.ReceptiveField(20, false)
            %
            %   See also: initializeFilters, computeSimilarity
            
            % Input parsing
            p = inputParser;
            addRequired(p, 'nLags', @(x) isnumeric(x) && isscalar(x));
            addOptional(p, 'fixedBaseline', false, @islogical);
            if nargin < 2
                parse(p, nLags);
            else
                parse(p, nLags, fixedBaseline);
            end
            
            % Constants
            DEFAULT_BIAS = 0;                % Default bias value (dimensionless)
            
            % Main logic - initialize receptive field
            obj.NLags = p.Results.nLags;
            obj.FixedBaseline = p.Results.fixedBaseline;
            obj.Bias = DEFAULT_BIAS;
            obj.Regularization = struct();
        end
        
        function initializeFilters(obj, filterSize)
            % Initialize separable filters and regularization matrices
            %
            % Input:
            %   filterSize - Array specifying size of each separable component
            
            obj.Bias = 0;
            obj.Regularization.gammaBias = zeros(1); % No regularization for the bias term
            
            obj.SeparableFilters = {};
            obj.Regularization.gammaMatrices = {};
            nFilters = numel(filterSize);
            
            for i = 1:nFilters
                obj.SeparableFilters{end+1} = ones(filterSize(i), 1);
                obj.Regularization.gammaMatrices{end+1} = eye(filterSize(i));
            end
            
            obj.updateCombinedFilter();
        end
        
        function updateFilter(obj, w, filterIndex)
            % Update a specific separable filter component
            %
            % Inputs:
            %   w - New filter weights
            %   filterIndex - Which separable component to update (1=temporal, 2=spatial)
            
            obj.SeparableFilters{filterIndex} = w;
            obj.updateCombinedFilter();
        end
        
        function updateCombinedFilter(obj)
            % Recompute combined filter from separable components
            if length(obj.SeparableFilters) == 2
                obj.Filter = obj.SeparableFilters{1} * obj.SeparableFilters{2}';
            else
              fprintf('ReceptiveField: WARNING - Only two separable filters are handled');
            end
        end
        
        function [w0, gamma] = initializeParams(obj, filterIndex)
            % Initialize parameters for optimization of specific filter component
            %
            % Input:
            %   filterIndex - Which component to initialize (1=temporal, 2=spatial)
            %
            % Outputs:
            %   w0 - Initial parameter vector
            %   gamma - Regularization matrix
            
            w0 = obj.SeparableFilters{filterIndex};
            gamma = obj.Regularization.gammaMatrices{filterIndex};
            
            % Add bias parameter if not using fixed baseline
            if ~obj.FixedBaseline
                w0 = [w0; obj.Bias];
                gamma = blkdiag(gamma, obj.Regularization.gammaBias);
            end
        end
        
        function updateFromSolution(obj, solution, filterIndex)
            % Update filter and bias from optimization solution
            %
            % Inputs:
            %   solution - Optimization result
            %   filterIndex - Which component was optimized
            
            if obj.FixedBaseline
                obj.updateFilter(solution, filterIndex);
            else
                obj.updateFilter(solution(1:end-1), filterIndex);
                obj.Bias = solution(end);
            end
        end
        
        function combined = getCombinedFilter(obj)
            % Get the combined non-separable filter
            combined = obj.Filter;
        end
        
        function filters = getSeparableFilters(obj)
            % Get the separable filter components
            filters = obj.SeparableFilters;
        end
        
        function b = getBias(obj)
            % Get the current bias term
            b = obj.Bias;
        end
        
        function reg = getRegularization(obj)
            % Get regularization parameters
            reg = obj.Regularization;
        end
        
        function normalizeSpatialFilter(obj)
            % Normalize spatial filter to have unit peak magnitude
            % This resolves the scale ambiguity inherent in separable filters
            if length(obj.SeparableFilters) >= 2
                scaling = max(abs(obj.SeparableFilters{2}));
                obj.SeparableFilters{1} = obj.SeparableFilters{1} * scaling;
                obj.SeparableFilters{2} = obj.SeparableFilters{2} / scaling;
                obj.updateCombinedFilter();
            end
        end
        
        function z = computeSimilarity(obj, X, zBaseline)
            % Core operation: compute similarity between receptive field and input
            % Works for any filter structure (separable, full, intermediate rank)
            % 
            % Inputs:
            %   X - Input data matrix
            %   zBaseline - Baseline offset (scalar or vector)
            %
            % Output:
            %   z - Linear predictor before nonlinearity
            
            z = filter2(obj.Filter, X, 'valid') + zBaseline + obj.Bias;
        end
        
        function penalty = computeRegularizationPenalty(obj)
            % Compute total regularization penalty for all filter components
            % Structure-aware regularization that adapts to filter representation
            %
            % Output:
            %   penalty - Total L2 regularization penalty
            
            penalty = 0;
            
            % Regularization for separable filter components
            nFilters = numel(obj.SeparableFilters);
            for i = 1:nFilters
                penalty = penalty + 0.5 * obj.SeparableFilters{i}' * ...
                    obj.Regularization.gammaMatrices{i}' * ...
                    obj.Regularization.gammaMatrices{i} * obj.SeparableFilters{i};
            end
            
            % Bias regularization
            penalty = penalty + 0.5 * obj.Regularization.gammaBias^2 * obj.Bias^2;
        end
        
    end
    
end