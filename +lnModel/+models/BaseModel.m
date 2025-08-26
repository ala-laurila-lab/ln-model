classdef (Abstract) BaseModel < handle
% BASEMODEL Abstract base class for all LN model types
%
% Provides common interface for all Linear-Nonlinear models including
% link functions, objective computation, and optimization method selection.
% Each model type explicitly declares its preferred solver method.
%
% NOTE: Models using Newton's method must also implement:
%   - computeObjectiveSingle(obj, y, z, w, gamma)
%   - computeGradient(obj, X, y, z, w, gamma) 
%   - computeHessian(obj, X, y, z, gamma)

  methods (Abstract)
    z = linkFunction(obj, y)
    y = invLinkFunction(obj, z)
    objVal = computeObjective(obj, X, y, zBaseline, receptiveField, includeRegularization)
    method = getEstimationMethod(obj)
  end
  
end