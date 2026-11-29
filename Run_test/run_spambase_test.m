function run_spambase_test(out)
% Run the five-fold Spambase experiment.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Functions'));
if nargin<1, out=fullfile(root,'results'); end
if ~isfolder(out)
    mkdir(out);
end
fits = run_real(root,"Spambase",out);
assert(height(fits)==45);
make_figures(root,fits,out);
end
