function run_wine_test(out)
% Run the five-fold Wine experiment.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Functions'));
if nargin<1, out=fullfile(root,'results'); end
if ~isfolder(out)
    mkdir(out);
end
fits = run_real(root,"Wine",out);
assert(height(fits)==40);
end
