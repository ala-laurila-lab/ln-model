%% ========================================================================
%  LN Model Package Tutorial - Synthetic RGC Data Analysis
%  ========================================================================
%
%  This script demonstrates how to use the LN model package by:
%    1. Generating synthetic retinal ganglion cell (RGC) data
%    2. Fitting a poireglin model to recover the ground truth filters
%    3. Visualizing the results to validate model performance
%
%  This is an educational example showing the complete LN modeling workflow.
%  Key focus: Understanding matrix padding and filter2 operations in the
%  predict() function for spatiotemporal convolution.
%
%% ========================================================================

clear; close all; clc;

% Display tutorial header
fprintf('\n');
fprintf('========================================================================\n');
fprintf('                    LN Model Package Tutorial                        \n');
fprintf('========================================================================\n');
fprintf('  This script demonstrates the LN model package with synthetic       \n');
fprintf('  retinal ganglion cell data and spatiotemporal convolution.          \n');
fprintf('========================================================================\n');
fprintf('\n');

% Set random seed for reproducibility
rng(42);

%% ========================================================================
%% Step 1: Define Parameters
%% ========================================================================
fprintf('Step 1: Setting up parameters...\n');

% --- Stimulus Parameters ---
nTimePoints      = 2000;     % Number of time points
nReps            = 2;        % Number of repetitions of the stimulus
nSpatialBins     = 30;       % Spatial filter length (1D for simplicity)
dt               = 0.01;     % Time bin size (10ms)
stimulusNoiseStd = 0.1  ;    % Standard deviation of white noise stimulus

% --- Model Parameters ---
nTimeBins        = 50;       % Temporal filter length (500ms at 10ms bins)
modelType        = 'poireg'; % Model type: 'poireglin', 'poireg', 'linreg', 'logreg'
cv               = true;     % Use cross-validation: true (LNModelCV) or false (LNModel)

% Display parameter summary
fprintf('   Dataset: %d time points × %d repetitions × %d spatial bins\n', ...
        nTimePoints, nReps, nSpatialBins);
fprintf('   Stimulus: White noise (σ = %.2f), Model: %s, CV: %s\n', ...
        stimulusNoiseStd, modelType, mat2str(cv));

%% ========================================================================
%% Step 2: Create Ground Truth Receptive Field
%% ========================================================================
fprintf('\nStep 2: Creating ground truth RGC-like receptive field...\n');

% --- Generate Separable Filters ---
% Temporal filter: biphasic response typical of RGCs
temporalFilter = createBiphasicTemporalFilter(nTimeBins, dt);

% Spatial filter: center-surround (difference of Gaussians)
spatialFilter = createCenterSurroundSpatialFilter(nSpatialBins);

% Display filter characteristics
fprintf('   Temporal: Biphasic (peak ~40ms, dip ~200ms)\n');
fprintf('   Spatial:  Center-surround (difference of Gaussians)\n');

%% ========================================================================
%% Step 3: Generate Synthetic Data using Simple Functions
%% ========================================================================
fprintf('\nStep 3: Generating synthetic stimulus and responses...\n');

% --- Generate Stimulus ---
X = lnModel.datagen.stimulus.whiteNoise([nTimePoints, nSpatialBins], stimulusNoiseStd);

% --- Create ReceptiveField and Configure Filters ---
rf = lnModel.rf.ReceptiveField(nTimeBins);
rf.initializeFilters([length(temporalFilter), length(spatialFilter)]);
rf.updateFilter(temporalFilter(:), 1);
rf.updateFilter(spatialFilter(:), 2);

% --- Generate Responses ---
y = lnModel.datagen.generateSyntheticData(X, rf, modelType, nReps);

% Display generation details
fprintf('   Simple functions: lnModel.datagen.stimulus.whiteNoise + lnModel.datagen.generateSyntheticData\n');
fprintf('   Generated dataset: [%d × %d] stimulus, [%d × 1] responses\n', size(X), length(y));

% Reshape responses for analysis
y_reps = reshape(y, nTimePoints, nReps);

% Display dataset dimensions and firing rate
fprintf('   Stimulus matrix:   [%d × %d]\n', size(X));
fprintf('   Response vector:   [%d × 1]\n', length(y));
fprintf('   Mean response:      %.2f\n', mean(y(:)));


%% ========================================================================
%% Step 4: Fit LNP Model
%% ========================================================================
cvText = '';
if cv
    cvText = ' with cross-validation';
end
fprintf('\nStep 4: Fitting %s model%s to recover filters...\n', modelType, cvText);

% --- Prepare Data for Training ---
if cv
    % For CV, keep responses in original shape: [nTimePoints × nReps]
    % This allows LNModelCV to detect multi-rep configuration automatically
    % Stimulus remains [nTimePoints × nSpatialBins] - CV handles replication
    fprintf('   Using multi-rep CV: each repetition becomes a CV fold\n');
    model = lnModel.LNModelCV(nTimeBins, modelType, 'scoring', 'objective');
    fprintf('   Created LNModelCV with %d regC values from %.0e to %.0e\n', ...
            length(model.RegCValues), min(model.RegCValues), max(model.RegCValues));
else
    % For standard training, repeat stimulus for each repetition: [nTimePoints*nReps × nSpatialBins]
    % This stacks the same stimulus nReps times to match response repetitions
    X = repmat(X, [nReps, 1]);
    
    % Flatten response matrix into column vector: [nTimePoints*nReps × 1]  
    % This concatenates all repetitions into a single vector for training
    y = y(:);
    model = lnModel.LNModel(nTimeBins, modelType);
end

% --- Train the Model ---
% No need to provide baseline - model will use zeros internally and optimize bias
fprintf('   Training model (this may take a moment)...\n');
model.fit(X, y);

% Display completion message based on model type
if cv
    fprintf('   ✅ CV model training completed! Best regC: %.0e\n', model.BestRegC);
    fprintf('   ✅ CV scores range: %.3f to %.3f\n', min(model.MeanCvScores), max(model.MeanCvScores));
else
    fprintf('   ✅ Model training completed!\n');
end

%% ========================================================================
%% Step 5: Evaluate Model Performance
%% ========================================================================
fprintf('\nStep 5: Evaluating model performance...\n');

% --- Generate Predictions ---
% The predict function will:
% 1. Pad X with zeros: XPad = [zeros(nLags-1, nCols); X]
% 2. Apply filter2(obj.filter, XPad, 'valid') for convolution
% 3. Add baseline (zeros) and learned bias term
if cv
    % For CV model, we need to replicate X to match flattened y for evaluation
    X_eval = repmat(X, [nReps, 1]);
    y_eval = y_reps(:);  % Flatten responses for evaluation
    yPred = model.predict(X_eval);
else
    % For standard model, X and y are already in correct format
    X_eval = X;
    y_eval = y;
    yPred = model.predict(X);
end

fprintf('   Prediction uses filter2 convolution on zero-padded stimulus\n');

% --- Detailed Explanation of predict() Function ---
fprintf('\n--- Detailed explanation of predict() function operations ---\n');
fprintf('1. Input X size: [%d x %d] (time x space)\n', size(X_eval));
fprintf('2. Zero-padding: XPad = [zeros(%d, %d); X]\n', model.NLags-1, size(X_eval,2));
fprintf('   - This ensures all timepoints in X can contribute to predictions\n');
fprintf('   - Without padding, first %d timepoints would be lost\n', model.NLags-1);
filters = model.getSeparableFilters();
fprintf('3. Separable filter: temporal [%d x 1] ⊗ spatial [1 x %d]\n', ...
        length(filters{1}), length(filters{2}));
fprintf('4. Combined filter size: [%d x %d]\n', size(model.getCombinedFilter()));
fprintf('5. filter2(filter, XPad, ''valid'') produces [%d x 1] output\n', length(yPred));
fprintf('   - ''valid'' mode: no additional padding beyond what we added\n');
fprintf('   - Each output point uses %d temporal lags across %d spatial locations\n', ...
        model.NLags, size(X_eval,2));

% --- Extract Learned Filters ---
filters = model.getSeparableFilters();
fittedTemporalFilter = filters{1};
fittedSpatialFilter = filters{2};

% Get ground truth filters from ReceptiveField
trueFilters = rf.getSeparableFilters();
temporalFilter = trueFilters{1};
spatialFilter = trueFilters{2};
trueFilter = rf.getCombinedFilter();

% Reconstruct fitted combined filter
fittedFilter = kron(fittedTemporalFilter, fittedSpatialFilter');

%% ========================================================================
%% Step 6: Calculate Performance Metrics
%% ========================================================================
fprintf('\nStep 6: Calculating performance metrics...\n');

% --- Response Prediction Quality ---
predCorr = corr(y_eval, yPred);

% --- Overall Filter Recovery ---
% Flatten for correlation comparison
filterCorr = corr(trueFilter(:), fittedFilter(:));

% --- Individual Filter Recovery ---
% Account for potential sign flips during optimization
tempCorrPos = corr(temporalFilter, fittedTemporalFilter);
tempCorrNeg = corr(temporalFilter, -fittedTemporalFilter);
tempCorr = max(tempCorrPos, tempCorrNeg);

spatCorrPos = corr(spatialFilter, fittedSpatialFilter);
spatCorrNeg = corr(spatialFilter, -fittedSpatialFilter);
spatCorr = max(spatCorrPos, spatCorrNeg);

% --- Error Metrics ---
mse = mean((y_eval - yPred).^2);
rmse = sqrt(mse);

%% ========================================================================
%% Step 7: Display Results
%% ========================================================================
fprintf('\n');
fprintf('========================================================================\n');
fprintf('                              RESULTS                                  \n');
fprintf('========================================================================\n');
fprintf('  Response Prediction:\n');
fprintf('    • Correlation: %.3f\n', predCorr);
fprintf('    • RMSE: %.3f\n', rmse);
fprintf('\n');
fprintf('  Filter Recovery:\n');
fprintf('    • Full filter correlation: %.3f\n', filterCorr);
fprintf('    • Temporal filter correlation: %.3f\n', tempCorr);
fprintf('    • Spatial filter correlation: %.3f\n', spatCorr);
fprintf('========================================================================\n');

%% ========================================================================
%% Step 8: Visualize Results
%% ========================================================================
fprintf('\nStep 8: Creating visualization...\n');

plotValidationResults(temporalFilter, spatialFilter, trueFilter, ...
                     fittedTemporalFilter, fittedSpatialFilter, fittedFilter, ...
                     y_eval, yPred, dt, predCorr, rmse, filterCorr, tempCorr, spatCorr);

%% ========================================================================
%% Tutorial Complete
%% ========================================================================
fprintf('\n');
fprintf('========================================================================\n');
fprintf('                        TUTORIAL COMPLETE                              \n');
fprintf('========================================================================\n');
fprintf('  ✅ Generated synthetic RGC data\n');
fprintf('  ✅ Fitted LN model using %s method\n', modelType);
fprintf('  ✅ Evaluated model performance\n');
fprintf('  ✅ Visualized the results\n');
fprintf('========================================================================\n');
fprintf('\n--- Next Steps ---\n');
fprintf('Try modifying parameters or exploring other model types:\n\n');
fprintf('Available model types:\n');
fprintf('  • ''poireglin'' (default): Adaptive link Poisson model\n');
fprintf('  • ''poireg'': Standard Poisson GLM with log link\n');
fprintf('  • ''linreg'': Linear regression with identity link\n');
fprintf('  • ''logreg'': Logistic regression with sigmoid link\n');
fprintf('\nCross-validation options:\n');
fprintf('  • cv = false (default): Standard LNModel with fixed regC\n');
fprintf('  • cv = true: LNModelCV with automatic regC selection\n');
fprintf('    - Multi-rep data: each repetition becomes a CV fold\n');
fprintf('    - Single-rep data: k-fold CV (default k=5)\n');
fprintf('    - Scoring: ''objective'' (unregularized) or ''cross_corr''\n');
fprintf('\nBaseline handling options:\n');
fprintf('  • model.fit(X, y)           - No baseline, bias optimized\n');
fprintf('  • model.fit(X, y, scalar)   - Scalar baseline, no bias optimization\n');
fprintf('  • model.fit(X, y, vector)   - Vector baseline, no bias optimization\n');
fprintf('\nDatasetBuilder filter configuration examples:\n');
fprintf('  • dataBuilder.configureTrueFilters({tempFilter, spatFilter})  - Separable 2D\n');
fprintf('  • dataBuilder.configureTrueFilters({f1, f2, f3})              - Higher-order separable\n');
fprintf('  • dataBuilder.configureTrueFilters(fullFilter)                - Non-separable filter\n');
fprintf('\nAdjustable stimulus parameters:\n');
fprintf('  • stimulusNoiseStd: Standard deviation of white noise\n');
fprintf('  • nTimePoints: Number of time points\n');
fprintf('  • nReps: Number of stimulus repetitions\n');
fprintf('  • cv: Enable cross-validation for automatic regC selection\n\n');

%% ========================================================================
%% HELPER FUNCTIONS
%% ========================================================================

function temporalFilter = createBiphasicTemporalFilter(nTimeBins, dt)
% Create a biphasic temporal filter typical of RGC responses
% Starts at zero, rises to peak, dips below zero, then returns to zero
    
    % Create time vector
    t = (0:nTimeBins-1) * dt;
    
    % --- Parameters for biphasic filter ---
    tauPeakRise  = 0.05;    % Fast rise time constant (50ms)
    tauPeakDecay = 0.10;    % Decay time constant (100ms)
    peakAmp      = 1.0;     % Peak amplitude
    tauDipRise   = 0.1;     % Dip rise time constant
    tauDipDecay  = 0.15;    % Dip decay time constant
    dipAmp       = -0.8;    % Dip amplitude (negative, smaller than peak)
    tauEnvDecay  = 0.15;    % Envelope decay time constant (200ms)
    
    % --- Create smooth biphasic filter using difference of exponentials ---
    
    % Positive component (early peak)
    positive = (exp(-t/tauPeakDecay) - exp(-t/tauPeakRise));
    positive = peakAmp * positive / max(positive);
    
    % Negative component (later dip)
    negative = (exp(-t/tauDipDecay) - exp(-t/tauDipRise));
    negative = dipAmp * negative / max(negative);
    
    % Combine components
    temporalFilter = positive + negative;
    
    % Add slowly decaying envelope to push weights to zero before end
    decayEnvelope = exp(-t / tauEnvDecay);
    temporalFilter = temporalFilter .* decayEnvelope;
    
    % Renormalize so max absolute weight is 1
    maxAbsVal = max(abs(temporalFilter));
    temporalFilter = temporalFilter / maxAbsVal;
    
    % Ensure column vector
    temporalFilter = temporalFilter(:);
end

function spatialFilter = createCenterSurroundSpatialFilter(nSpatialBins)
% Create a center-surround spatial filter (difference of Gaussians)
    
    % Create spatial grid
    x = linspace(-2, 2, nSpatialBins);
    
    % --- Parameters for Difference of Gaussians (DoG) filter ---
    sigmaCtr = 0.3;  % Center sigma (narrow)
    sigmaSur = 0.8;  % Surround sigma (wide)
    ampCtr   = 1.0;  % Center amplitude (positive)
    ampSur   = 0.5;  % Surround amplitude (smaller)
    
    % --- Create difference of Gaussians ---
    center    = ampCtr * exp(-x.^2 / (2*sigmaCtr^2));
    surround  = ampSur * exp(-x.^2 / (2*sigmaSur^2));
    spatialFilter = center - surround;
    
    % Normalize to unit maximum absolute value
    maxAbsVal = max(abs(spatialFilter));
    spatialFilter = spatialFilter / maxAbsVal;
    
    % Ensure column vector
    spatialFilter = spatialFilter(:);
end

function plotValidationResults(trueTemp, trueSpatial, trueFilter, ...
                              fittedTemp, fittedSpatial, fittedFilter, ...
                              y, yPred, dt, predCorr, rmse, filterCorr, tempCorr, spatCorr)
% Plot comprehensive validation results comparing true vs fitted filters
    
    % --- Create Figure ---
    figure('Position', [100, 100, 1200, 800], 'Name', 'LN Model Validation');
    
    % --- Temporal Filters Comparison ---
    subplot(2, 3, 1);
    t = (0:length(trueTemp(:))-1) * dt * 1000; % Convert to ms
    plot(t, trueTemp(:), 'k-', 'LineWidth', 2.5); hold on;
    plot(t, fittedTemp(:), 'r--', 'LineWidth', 2);
    plot(t, -fittedTemp(:), 'b--', 'LineWidth', 2);
    xlabel('Time (ms)', 'FontSize', 11);
    ylabel('Filter amplitude', 'FontSize', 11);
    title('Temporal Filters', 'FontSize', 12, 'FontWeight', 'bold');
    legend('True', 'Fitted', 'Fitted (flipped)', 'Location', 'southeast');
    grid on; grid minor;
    
    % --- Spatial Filters Comparison ---
    subplot(2, 3, 2);
    x = linspace(-2, 2, length(trueSpatial(:)));
    plot(x, trueSpatial(:), 'k-', 'LineWidth', 2.5); hold on;
    plot(x, fittedSpatial(:), 'r--', 'LineWidth', 2);
    plot(x, -fittedSpatial(:), 'b--', 'LineWidth', 2);
    xlabel('Spatial position', 'FontSize', 11);
    ylabel('Filter amplitude', 'FontSize', 11);
    title('Spatial Filters', 'FontSize', 12, 'FontWeight', 'bold');
    legend('True', 'Fitted', 'Fitted (flipped)', 'Location', 'southeast');
    grid on; grid minor;
    
    % --- Response Prediction Scatter Plot ---
    subplot(2, 3, 3);
    plot(y, yPred, 'k.', 'MarkerSize', 4);
    hold on;
    xlabel('True response', 'FontSize', 11);
    ylabel('Predicted response', 'FontSize', 11);
    title('Response Prediction', 'FontSize', 12, 'FontWeight', 'bold');
    grid on; axis equal;
    
    % --- True Filter Heatmap ---
    subplot(2, 3, 4);
    imagesc(trueFilter);
    colorbar;
    xlabel('Spatial dimension', 'FontSize', 11);
    ylabel('Temporal dimension', 'FontSize', 11);
    title('True Combined Filter', 'FontSize', 12, 'FontWeight', 'bold');
    set(gca, 'XTick', [], 'YTick', []);
    
    % --- Fitted Filter Heatmap ---
    subplot(2, 3, 5);
    imagesc(fittedFilter);
    colorbar;
    xlabel('Spatial dimension', 'FontSize', 11);
    ylabel('Temporal dimension', 'FontSize', 11);
    title('Fitted Combined Filter', 'FontSize', 12, 'FontWeight', 'bold');
    set(gca, 'XTick', [], 'YTick', []);
    
    % --- Results Summary Text ---
    subplot(2, 3, 6);
    axis off;
    
    % Create formatted results text
    resultsText = sprintf(['PERFORMANCE METRICS\n' ...
                          '==================\n\n' ...
                          'Response Prediction:\n' ...
                          '  Correlation: %.3f\n' ...
                          '  RMSE: %.3f\n\n' ...
                          'Filter Recovery:\n' ...
                          '  Full filter r: %.3f\n' ...
                          '  Temporal r: %.3f\n' ...
                          '  Spatial r: %.3f'], ...
                          predCorr, rmse, filterCorr, tempCorr, spatCorr);
    
    % Display text with better formatting
    text(0.1, 0.9, resultsText, 'Units', 'normalized', ...
         'VerticalAlignment', 'top', 'FontName', 'monospace', ...
         'FontSize', 12, 'Interpreter', 'none', ...
         'BackgroundColor', [0.95 0.95 0.95], ...
         'EdgeColor', [0.7 0.7 0.7], ...
         'Margin', 10);
    
    % Improve overall appearance
    set(gcf, 'Color', 'white');
end