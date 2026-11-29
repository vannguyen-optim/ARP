function [fits,summary,folder]=run_improvement_test(datasets,folds,settings,out)
% Matched solver comparisons. Examples:
% run_improvement_test("Wine",1,.2)
% run_improvement_test(["Spambase","Wine"],1:5,[.2 .5 .8])
if nargin<1, datasets=["Spambase","Wine"]; end
if nargin<2, folds=1:5; end
if nargin<3, settings=[.2 .5 .8]; end
datasets=reshape(string(datasets),1,[]);
folds=reshape(folds,1,[]); settings=reshape(settings,1,[]);
assert(~isempty(datasets) && all(ismember(datasets,["Spambase","Wine"])) ...
    && numel(unique(datasets))==numel(datasets),'Choose Spambase and/or Wine once each.');
assert(~isempty(folds) && all(ismember(folds,1:5)) && numel(unique(folds))==numel(folds), ...
    'Choose distinct original fold numbers from 1 to 5.');
assert(~isempty(settings) && all(ismember(settings,[.2 .5 .8])) && ...
    numel(unique(settings))==numel(settings),'Choose distinct aspirations from .2, .5 and .8.');
root=fileparts(fileparts(fileparts(mfilename('fullpath')))); addpath(fullfile(root,'Functions'));
if nargin<4
    out=fullfile(root,'results');
    parent=fullfile(out,'improvement');
    if ~isfolder(parent), mkdir(parent); end
    folder=tempname(parent);
else
    folder=fullfile(out,'improvement');
end
if ~isfolder(folder), mkdir(folder); end
fprintf('Matched comparison records: %s\n',folder);
fits=table;
for dataset=datasets
    rows=compare_real_fits(root,dataset,folds,settings,folder,out);
    if isempty(fits), fits=rows; else, fits=[fits;rows]; end
end
writetable(fits,fullfile(folder,'matched_fits.csv'));
keys={'Dataset','Setting','Variant'};
summary=unique(fits(:,keys),'rows','stable');
metrics={'Fits','Certified','MedianCertificate','MedianMerit','MedianSupport', ...
    'MeanError1','MeanError2','MedianSeconds'};
for m=1:numel(metrics), summary.(metrics{m})=nan(height(summary),1); end
for i=1:height(summary)
    ids=fits.Dataset==summary.Dataset(i) & fits.Setting==summary.Setting(i) & ...
        fits.Variant==summary.Variant(i);
    t=fits(ids,:);
    assert(height(t)==numel(folds) && numel(unique(t.Fold))==numel(folds));
    summary.Fits(i,1)=height(t);
    summary.Certified(i,1)=sum(t.Certified);
    summary.MedianCertificate(i,1)=median(t.Certificate);
    summary.MedianMerit(i,1)=median(t.Merit);
    summary.MedianSupport(i,1)=median(t.Support);
    summary.MeanError1(i,1)=mean(t.Error1);
    summary.MeanError2(i,1)=mean(t.Error2);
    summary.MedianSeconds(i,1)=median(t.Seconds);
end
writetable(summary,fullfile(folder,'matched_summary.csv'));
end
