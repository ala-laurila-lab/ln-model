# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important Notes for Claude Code

- **No MATLAB Access**: Claude Code does not have access to MATLAB for testing. All code changes should be syntactically correct and follow MATLAB conventions, but functionality must be verified by running the code locally.
- **Code Comments**: Comments should only describe what the current code does. Do not include references to changes, refactoring, previous implementations, or what was removed. Comments should be present-tense descriptions of functionality.
- **Indentation**: Use 2 spaces for indentation (not tabs).
- **Property Naming**: Class properties use **PascalCase** (e.g., `NLags`, `ModelType`, `DebugLevel`), variables and struct fields use **camelCase** as per the style guide.

## Project Overview

This repository contains a clean, component-based MATLAB implementation of Linear-Nonlinear (LN) models for neural data analysis. The framework uses a modern architecture with separate model types, components, and solvers for maintainability and extensibility.

## Repository Structure

```
ln-model/                        % Root directory
├── +lnModel/                    % Main LN model package
│   ├── LNModel.m               % Main coordinator class
│   ├── LNModelCV.m             % Cross-validated model with hyperparameter selection
│   ├── +rf/                    % Receptive field estimation package
│   │   ├── ReceptiveField.m    % Manages receptive field computations
│   │   └── RFEstimator.m       % Handles alternating optimization
│   ├── +models/                % Model types with simplified hierarchy
│   │   ├── BaseModel.m         % Single base class for all model types
│   │   ├── +optimization/      % Mathematical optimization methods
│   │   │   ├── NewtonMethod.m  % Self-contained Newton's method
│   │   │   └── LeastSquares.m  % Closed-form least squares solution
│   │   ├── PoiRegLinModel.m    % Adaptive link Poisson model
│   │   ├── PoiRegModel.m       % Standard Poisson GLM
│   │   ├── LinRegModel.m       % Linear regression (much simplified)
│   │   └── LogRegModel.m       % Logistic regression
│   └── +datagen/               % Synthetic data generation utilities
│       ├── generateSyntheticData.m % Generate synthetic neural responses
│       └── +stimulus/          % Stimulus generation functions
│           └── whiteNoise.m    % White noise stimulus generation
├── docs/
│   └── STYLEGUIDE.md           % Code style and review guidelines
├── scripts/
│   └── exampleUsage.m          % Comprehensive usage tutorial
├── tests/                      % Test and validation files
│   └── testLinkFunctions.m     % Link function validation tests
├── README.md                   % Project documentation
└── CLAUDE.md                   % This documentation file
```

## Core Architecture

### Simplified Component Design

The architecture uses a clean, neuroscience-focused design:

- **LNModel**: Main coordinator that delegates to RF estimation and model types
- **LNModelCV**: Cross-validated version with automatic hyperparameter selection
- **ReceptiveField**: Manages receptive field computations and filter operations
- **RFEstimator**: Implements alternating optimization for RF parameter estimation
- **Model Types**: Encapsulate link functions and automatically select appropriate optimization methods
- **Data Generation**: Utilities for creating synthetic neural data with controllable noise models

### Model Types (`+models/`)

All model types extend the single `BaseModel` abstract base class:

1. **PoiRegLinModel** (`'poireglin'`): Adaptive link function transitioning between log and linear regimes (uses Newton's method)
2. **PoiRegModel** (`'poireg'`): Standard Poisson GLM with log link function (uses Newton's method)
3. **LinRegModel** (`'linreg'`): Linear regression with identity link (uses closed-form solution)
4. **LogRegModel** (`'logreg'`): Logistic regression with sigmoid link (uses Newton's method)

### Key Methods

**LNModel:**
- `lnModel.LNModel(nLags, modelType)`: Constructor with component initialization
- `fit(X, y, baseline)`: Training using RFEstimator and automatic optimization method selection
- `predict(X, baseline)`: Generate predictions using model type's link functions
- `getSeparableFilters()`: Access filters through ReceptiveField
- `getCombinedFilter()`: Access combined non-separable filter

**LNModelCV:**
- `lnModel.LNModelCV(nLags, modelType, 'regCValues', values)`: Constructor with CV parameters
- `fit(X, y, baseline)`: Performs cross-validation and trains final model with best parameters
- All prediction and filter access methods delegate to the best trained model

## Model-Specific Constants

### PoiRegLinModel Constants:
- `K_VALS`: logspace(log10(0.125), log10(128), 11) - parameter grid for optimization
- `Y_MIN`: 1e-4 - minimum response value handled by link functions
- `REG_C`: 1e2 - default regularization strength

### PoiRegModel Constants:
- `Y_MIN`: 1e-4 - minimum response value handled by link functions
- `REG_C`: 1e2 - default regularization strength

## Usage Patterns

### Basic Model Creation:
```matlab
% Create different model types
model1 = lnModel.LNModel(10, 'poireglin');  % Adaptive link (default)
model2 = lnModel.LNModel(10, 'poireg');     % Standard Poisson GLM
model3 = lnModel.LNModel(10);               % Defaults to 'poireglin'
model4 = lnModel.LNModel(10, 'logreg');     % Logistic regression

% All models use identical training/prediction interface
model1.fit(X, y, baseline);
yHat = model1.predict(X_test, baseline_test);

% Access filters through clean interface
filters = model1.getSeparableFilters();
combinedFilter = model1.getCombinedFilter();
bias = model1.getBias();

% Cross-validated model with automatic hyperparameter selection
modelCV = lnModel.LNModelCV(20, 'poireglin', ...
    'regCValues', logspace(-4, 2, 10), 'scoring', 'objective');
modelCV.fit(X, y, baseline);
fprintf('Best regC: %.2e\n', modelCV.BestRegC);

% Generate synthetic data
X = lnModel.datagen.stimulus.whiteNoise([1000, 30], 0.1);
y = lnModel.datagen.generateSyntheticData(X, rf, 'poireg', 5);
```

## Mathematical Framework

All models implement separable receptive fields: `z = w_temporal ⊗ w_spatial * X + bias + baseline`

**Link Functions:**
- **PoiRegLinModel**: Adaptive transition between log and linear regimes based on parameter `k`
- **PoiRegModel**: Standard log link `z = log(y)`  
- **LinRegModel**: Identity link `z = y` (not implemented)

**Optimization:**
- **Newton Method**: Self-contained class used by nonlinear models (PoiRegLinModel, PoiRegModel, LogRegModel)
- **Least Squares**: Closed-form solution used by linear models (LinRegModel)
- **Alternating Minimization**: Handled by RFEstimator component with automatic method selection

## Optimization Method Selection

Models automatically select the appropriate optimization method based on their mathematical properties:

```matlab
% Model determines which optimization method to use
method = modelType.getEstimationMethod();
solution = method.estimate(X, y, zBaseline, w0, gamma, debugLevel);

% Linear models override usesClosedForm() to return true
function result = usesClosedForm(obj)
  result = true;  % LinRegModel uses closed-form solution
end
```

## Diagnostics and Testing

### Debug Levels:
- **0**: Silent operation (default)
- **1**: Basic convergence information for alternating minimization
- **2**: Gradient validation for Newton's method (raises errors on validation failure)

### Test Suite (`tests/`)

Testing framework for model validation:

1. **testLinkFunctions.m**: Validates link function roundtrip accuracy across all model types

Run tests with debug level 2 to enable gradient validation that will error on failures.

### Cross-Validation

**LNModelCV** supports two data configurations:
1. **Multi-rep**: Response matrix has multiple columns, each repetition becomes a CV fold
2. **Single-rep**: Single response vector, uses k-fold cross-validation

**Scoring metrics**:
- **'objective'**: Unregularized objective function (default)
- **'cross_corr'**: Cross-correlation between predictions and responses

## Documentation and Style Guidelines

### Code Style (`docs/STYLEGUIDE.md`)

The repository includes comprehensive code style guidelines covering:

- **Naming Conventions**: camelCase for variables/functions, **PascalCase for class properties**, PascalCase for classes
- **Code Structure**: Mandatory function structure order (input parsing, constants, configuration, main logic)
- **Constants Management**: UPPER_CASE constants with inline comments and units
- **Input Validation**: Uses `inputParser` for backward compatibility
- **Documentation Standards**: MATLAB standard function headers with examples

### Key Property Names (PascalCase)

**LNModel properties:**
- `NLags`, `ReceptiveField`, `RfEstimator`, `ModelType`, `DebugLevel`, `FixedBaseline`, `UserData`

**LNModelCV properties:**
- `NLags`, `BaseModel`, `BestModel`, `RegCValues`, `NFolds`, `Scoring`, `BestRegC`, `CvResults`, `MeanCvScores`, `MultiRep`, `UserData`

**ReceptiveField properties:**
- `SeparableFilters`, `Filter`, `Bias`, `Regularization`, `FixedBaseline`, `NLags`

**RFEstimator properties:**
- `DebugLevel`

## Implementation Notes

- **Neuroscience-Focused Architecture**: Clear terminology throughout (`RFEstimator`, `+rf/` package)
- **Simplified Component Design**: Clean separation between RF estimation (`+rf/`) and model types (`+models/`)
- **Smart Optimization Selection**: Models automatically choose between Newton's method and closed-form solutions
- **Self-Contained Methods**: Optimization classes contain all necessary utilities as private methods
- **Single Base Class**: All model types extend `BaseModel` with conditional behavior
- **Cross-Validation Support**: LNModelCV handles both multi-rep and single-rep data configurations
- **Synthetic Data Generation**: Utilities for creating controllable synthetic neural data
- **Style Guide Compliance**: All class properties use PascalCase naming convention
- **Direct Parameter Passing**: No complex configuration objects - methods take parameters directly
- **Extensible Design**: New model types easily added by extending BaseModel
- **Comprehensive Example**: exampleUsage.m demonstrates complete workflow with synthetic RGC data