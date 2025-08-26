function testLinkFunctions()
  % TEST_LINK_FUNCTIONS Verify link function roundtrip accuracy
  %   TEST_LINK_FUNCTIONS() tests all model types for link function consistency
  %
  %   Validates that link and inverse link functions are proper inverses
  %   by testing roundtrip accuracy across all model types. Tests both
  %   forward and inverse transformations with numerical tolerance.
  %
  %   Tested models: PoiRegLinModel, PoiRegModel, LinRegModel, LogRegModel
  %
  %   Example:
  %       test_link_functions()
  %
  %   See also: lnModel.models

  fprintf('Testing Link Function Roundtrips...\n');

  try
    % Constants
    NUMERICAL_TOLERANCE = 1e-10;  % Tolerance for roundtrip test accuracy

    % Main logic - test all model link functions
    y_test = [0.1, 1.0, 5.0];
    y_test_logistic = [0.1, 0.5, 0.9];
    
    % Test 1: PoiRegLin adaptive link
    fprintf('1. Testing PoiRegLin link functions...\n');
    model1 = lnModel.models.PoiRegLinModel();
    z1 = model1.linkFunction(y_test);
    y1 = model1.invLinkFunction(z1);
    error1 = max(abs(y_test - y1));
    fprintf('   PoiRegLin: y=%s -> z=%s -> y=%s\n', mat2str(y_test), mat2str(z1), mat2str(y1));
    fprintf('   Max roundtrip error: %g\n', error1);
    assert(error1 < NUMERICAL_TOLERANCE, 'PoiRegLin roundtrip error too large: %g', error1);
    fprintf('   ✓ PoiRegLin roundtrip test passed\n');
    
    % Test 2: PoiReg log link
    fprintf('2. Testing PoiReg link functions...\n');
    model2 = lnModel.models.PoiRegModel();
    z2 = model2.linkFunction(y_test);
    y2 = model2.invLinkFunction(z2);
    error2 = max(abs(y_test - y2));
    fprintf('   PoiReg: y=%s -> z=%s -> y=%s\n', mat2str(y_test), mat2str(z2), mat2str(y2));
    fprintf('   Max roundtrip error: %g\n', error2);
    assert(error2 < NUMERICAL_TOLERANCE, 'PoiReg roundtrip error too large: %g', error2);
    fprintf('   ✓ PoiReg roundtrip test passed\n');
    
    % Test 3: LinReg identity link
    fprintf('3. Testing LinReg link functions...\n');
    model3 = lnModel.models.LinRegModel();
    z3 = model3.linkFunction(y_test);
    y3 = model3.invLinkFunction(z3);
    error3 = max(abs(y_test - y3));
    fprintf('   LinReg: y=%s -> z=%s -> y=%s\n', mat2str(y_test), mat2str(z3), mat2str(y3));
    fprintf('   Max roundtrip error: %g\n', error3);
    assert(error3 < NUMERICAL_TOLERANCE, 'LinReg roundtrip error too large: %g', error3);
    fprintf('   ✓ LinReg roundtrip test passed\n');
    
    % Test 4: LogReg logistic link
    fprintf('4. Testing LogReg link functions...\n');
    model4 = lnModel.models.LogRegModel();
    z4 = model4.linkFunction(y_test_logistic);
    y4 = model4.invLinkFunction(z4);
    error4 = max(abs(y_test_logistic - y4));
    fprintf('   LogReg: y=%s -> z=%s -> y=%s\n', mat2str(y_test_logistic), mat2str(z4), mat2str(y4));
    fprintf('   Max roundtrip error: %g\n', error4);
    assert(error4 < NUMERICAL_TOLERANCE, 'LogReg roundtrip error too large: %g', error4);
    fprintf('   ✓ LogReg roundtrip test passed\n');
    
    fprintf('\n✓ All link function roundtrip tests passed successfully!\n');
    fprintf('Maximum roundtrip error across all models: %g\n', max([error1, error2, error3, error4]));
    
  catch err
    fprintf('\n✗ Link function test failed with error:\n');
    fprintf('Error: %s\n', err.message);
    fprintf('Stack trace:\n');
    for i = 1:length(err.stack)
      fprintf('  %s (line %d)\n', err.stack(i).name, err.stack(i).line);
    end
  end
end