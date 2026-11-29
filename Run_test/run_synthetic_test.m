function run_synthetic_test(out)
% Run the global-oracle and paired-coordinate synthetic benchmarks.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Functions'));
if nargin<1, out=fullfile(root,'results'); end
if ~isfolder(out)
    mkdir(out);
end
synthetic = run_synthetic(root,out);
assert(height(synthetic)==242);

ratios = [.55; .75; 1.25];
scalar = synthetic(synthetic.Dimension==1,:);
assert(all(scalar.GlobalGap>=-1e-8));
values = zeros(numel(ratios),5);
for i=1:numel(ratios)
    t = scalar(scalar.Ratio==ratios(i),:);
    assert(height(t)==54);
    values(i,:) = [sum(t.Certificate<=1e-6), sum(t.GlobalGap<=1e-8), ...
        sum(t.Support==0), median(t.Steps), max(t.GlobalGap)];
end
oracle = array2table([ratios,values],'VariableNames', ...
    {'Ratio','Certified','GlobalHits','ZeroReturns','MedianSteps','MaxGap'});
writetable(oracle,fullfile(out,'oracle_summary.csv'));

dims = repelem([40;80],4);
settings = repmat([ratios;NaN],2,1);
method = strings(8,1);
values = zeros(8,5);
for i=1:numel(dims)
    t = synthetic(synthetic.Dimension==dims(i),:);
    if isnan(settings(i))
        t = t(t.Method=="SmoothSQP",:);
        method(i) = "SM-SQP";
    else
        t = t(t.Method=="ARP" & t.Ratio==settings(i),:);
        method(i) = sprintf('ARP %.2f',settings(i));
    end
    assert(height(t)==10);
    values(i,:) = [sum(t.Certificate<=1e-6), median(t.Steps), ...
        median(t.Merit), median(t.Support), median(t.RMSE)];
end
paired = [table(dims,method,'VariableNames',{'Dimension','Method'}), ...
    array2table(values,'VariableNames', ...
    {'Certified','MedianSteps','MedianMerit','MedianSupport','MedianRMSE'})];
writetable(paired,fullfile(out,'paired_summary.csv'));
end
