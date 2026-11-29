function results = run_prediction_test(dataset, foldIds, out)
% Grouped-fold prediction comparison. Examples:
%   run_prediction_test("Spambase",1)    % one fold
%   run_prediction_test("Spambase")      % all five folds; completed folds reused
%   run_prediction_test("Wine")
if nargin < 2, foldIds = 1:5; end
if nargin < 3, out = []; end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Functions'));
results = tune_prediction(root,dataset,foldIds,out);
end
