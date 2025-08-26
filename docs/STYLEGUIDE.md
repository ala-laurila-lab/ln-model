# MATLAB Code Review Guide

## Code Quality Standards

### 1. Naming Conventions

#### Variables and Functions
- **camelCase** for variables and functions (`calculateMean`, `imageData`)
- **PascalCase** for classes (`DataProcessor`, `SignalAnalyzer`)
- **Descriptive names** over abbreviations (`imageHandle` not `imgH`)
- **Boolean variables** start with `is`, `has`, `can` (`isVisible`, `hasAlpha`)

#### Class Properties
- **PascalCase** for class properties (`CoreData`, `SampleRate`, `UserData`)
- Reserved property `UserData` can be used as a container for user-defined metadata

#### Struct Fields (including `UserData`)
- **camelCase** for struct fields (`positions`, `experimentName`, `isBaseline`)
- Struct fields represent flexible, user-supplied metadata and should be treated like variables

#### Files and Packages
- **MATLAB Files (.m)**: camelCase for functions and scripts (`plotResults.m`, `loadData.m`), PascalCase for class files (`MyClass.m`)
- **Packages**: camelCase for all packages (`+myPackage/`, `+utils/`, `+dataProcessing/`, `+internal/`)
- **Non-MATLAB Files**: lowercase with underscores (`sample_data.csv`, `config_file.yaml`), standard conventions for special files (`README.md`, `LICENSE`)

### 2. Constants, Configuration, and Magic Numbers
- **UPPER_CASE** with underscores (`MAX_ITERATIONS`, `FONT_SIZE_CM`)
- **Define all constants** at the top of the main function with inline comments
- **Include units** in variable names and comments when applicable
- **Show relationships** between related constants
- **No hardcoded values** in calculations

**Inline comment format:**
```matlab
% Constants
MAX_ITERATIONS = 100;                % Maximum allowed iterations
TOLERANCE_CM = 0.01;                 % Convergence tolerance in cm
SCREEN_DPI = 72;                     % Screen resolution for pixel conversions
```

### 3. Code Structure and Formatting
- **Two spaces for indentation** throughout
- **Group related operations** with section comments
- **Add whitespace** between logical sections
- **Align similar statements** for readability
- **Try to maintain single function structure** for script-like functions

### 4. Function Design

#### Function Structure Order
Functions must follow this exact order when applicable for consistency and readability:

1. **Input Parsing** - First, handle all input validation (always required)
2. **Constants** - Define all constants with units and comments (include only if needed)
3. **Configuration** - Load configuration values (include only if needed)
4. **Main Logic** - Implementation sections with clear headers (always required)

**Complete Structure Example:**
```matlab
function result = myFunction(varargin)
  % Input parsing
  p = inputParser;
  addParameter(p, 'threshold', 0.5, @(x) isnumeric(x) && isscalar(x));
  parse(p, varargin{:});
  threshold = p.Results.threshold;
  
  % Constants
  MAX_ITERATIONS = 100;                % Maximum allowed iterations
  TOLERANCE_CM = 0.01;                 % Convergence tolerance in cm
  DEFAULT_LINE_WIDTH = 2;              % Default plot line width
  
  % Configuration
  config = getConfig();
  colors = config.style.colors;
  
  % Main logic - algorithm implementation
  % ... implementation here
end
```

**Minimal Structure Example (no constants or config needed):**
```matlab
function result = simpleFunction(input1, input2)
  % Input parsing
  p = inputParser;
  addRequired(p, 'input1', @isnumeric);
  addRequired(p, 'input2', @ischar);
  parse(p, input1, input2);
  
  % Main logic - process inputs
  result = processData(input1, input2);
end
```

**Section Guidelines:**
- **Always include**: Input parsing, Main logic
- **Include Constants section** when: Function uses magic numbers or repeated values
- **Include Configuration section** when: Function calls `getConfig()` or similar
- **Omit sections** when they would be empty - never include empty sections with "(none needed)" comments

#### Input Validation
- **Use `inputParser`** for backward compatibility (not `arguments`)
- **Validate critical inputs** early in the function
- **Provide meaningful error messages** with context
- **Use descriptive variable names** in validation functions

#### Documentation and Comments
- **Function header** follows MATLAB standard format with proper structure
- **Inline comments** only for complex logic
- **Remove redundant comments** that repeat the code
- **Section comments** should describe the purpose, not the implementation
- **Use descriptive section headers** that group related operations
- **Avoid references to old file versions and code history.

**MATLAB Standard Function Header:**
```matlab
function myFunction(input1, input2)
% MYFUNCTION Brief one-line description of the function
%   MYFUNCTION() describes default behavior with no inputs
%   
%   MYFUNCTION(INPUT1) describes behavior with one input:
%   - INPUT1: type and description
%
%   MYFUNCTION(INPUT1, INPUT2) describes behavior with multiple inputs:
%   - INPUT1: type and description  
%   - INPUT2: type and description
%
%   Detailed description of what the function does, its purpose,
%   and any important implementation details.
%
%   Example:
%       myFunction(data, true)    % Brief description
%       myFunction(data, false)   % Another example
%
%   See also: relatedFunction1, relatedFunction2
```

## Review Checklist

### Before Approval:
- [ ] All variables have descriptive camelCase names
- [ ] No magic numbers - constants defined at top with inline comments
- [ ] Two-space indentation used consistently
- [ ] Uses `inputParser` for input validation (variable named `p`)
- [ ] Function has proper MATLAB standard documentation header
- [ ] File naming follows conventions
- [ ] Code groups related operations with clear section headers
- [ ] Function follows mandatory structure order: 1) input parsing, 2) constants (if needed), 3) configuration (if needed), 4) main logic
- [ ] All constants include units and brief explanations in inline comments
- [ ] Header includes examples and "See also" references
- [ ] No undefined variables or critical bugs
- [ ] No unused variables - remove or comment out unused variable declarations
- [ ] Constants defined only in main function, passed to helpers as needed
- [ ] Sections only included when actually needed (no empty "Constants" or "Configuration" sections)

### Quality Indicators:
- [ ] Code is self-documenting through good naming
- [ ] Mathematical relationships between constants are clear
- [ ] Error messages provide helpful context
- [ ] Function maintains its intended structure and flow

---