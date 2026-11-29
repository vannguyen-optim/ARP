function archive = run_all
% Recompute every published comparison in a new results folder.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'Functions'),fullfile(root,'Run_test'), ...
    fullfile(root,'Run_test','optional'));
for name = ["quadprog","fmincon","fitclinear","lasso"]
    assert(~isempty(which(name)),'Required MATLAB function %s is unavailable.',name);
end
results = fullfile(root,'results');
if ~isfolder(results), mkdir(results); end
[~,runID] = fileparts(tempname(results));
started = datetime('now');
started.Format = 'yyyyMMdd_HHmmss';
stamp = char(started);
started.Format = 'yyyy-MM-dd HH:mm:ss';
out = fullfile(results,['run_' stamp '_' runID]);
mkdir(out);
fprintf('Official ARP run folder: %s\n',out);

fprintf('[1/6] Scalar oracle and paired regression benchmarks\n');
run_synthetic_test(out);
fprintf('[2/6] Spambase: fixed aspirations and baselines\n');
run_spambase_test(out);
fprintf('[3/6] Wine: fixed aspirations and baselines\n');
run_wine_test(out);
fprintf('[4/6] Matched stationarity comparisons on both data sets\n');
run_improvement_test(["Spambase","Wine"],1:5,[.2 .5 .8],out);
fprintf('[5/6] Held-out Spambase prediction\n');
run_prediction_test("Spambase",1:5,out);
fprintf('[6/6] Held-out Wine prediction\n');
run_prediction_test("Wine",1:5,out);

environment = ["MATLAB " + string(version); "Platform: " + string(computer); ...
    "Run started: " + string(started); "Computation finished: " + string(datetime('now'))];
for toolbox = ["optim","stats"]
    info = ver(char(toolbox));
    if ~isempty(info)
        environment(end+1) = string(info.Name) + " " + string(info.Version); %#ok<AGROW>
    end
end
if ismac
    [~,chip] = system('sysctl -n machdep.cpu.brand_string');
    [~,cores] = system('sysctl -n hw.physicalcpu');
    [~,ram] = system('sysctl -n hw.memsize');
    environment = [environment(:); "Processor: " + strtrim(string(chip)); ...
        "Physical CPU cores: " + strtrim(string(cores)); ...
        "Memory (GiB): " + string(str2double(ram)/2^30)];
end
writelines(environment,fullfile(out,'environment.txt'));
archive = create_report(out);
fprintf('Completed all six stages. Results archive:\n%s\n',archive);
end

function archive = create_report(out)
% Check the exported results themselves before packaging this run.
out = string(out);
checked_table(out,"synthetic.csv",242,["Merit","Certificate"]);
checked_table(out,"oracle_summary.csv",3,["Certified","GlobalHits"]);
checked_table(out,"paired_summary.csv",8,["MedianSupport","MedianRMSE"]);
matched = checked_table(out,"improvement/matched_fits.csv",105, ...
    ["Certificate","Merit","Violation","Support","Error1","Error2"]);
matchedSummary = checked_table(out,"improvement/matched_summary.csv",21, ...
    ["Certified","MedianCertificate","MeanError1","MeanError2"]);
assert(all(matchedSummary.Fits==5),'Incomplete matched comparison.');
for name = ["Spambase","Wine"]
    if name=="Spambase"
        fixedRows=45; fixedGroups=9; variants=45; predRows=30; predGroups=6; observations=4601;
    else
        fixedRows=40; fixedGroups=8; variants=60; predRows=15; predGroups=3; observations=6497;
    end
    fixed = checked_table(out,name+"_folds.csv",fixedRows,["Support","Error1","Error2"]);
    checked_table(out,lower(name)+"_summary.csv",fixedGroups,"MedianSupport");
    prefix = "prediction/prediction_"+lower(name);
    pred = checked_table(out,prefix+"_folds.csv",predRows, ...
        ["Support","Group1Error","Group2Error"]);
    checked_table(out,prefix+"_summary.csv",predGroups, ...
        ["MedianSupport","MeanGroup1Error","MeanGroup2Error"]);
    assert(isequal(unique(fixed.Fold),(1:5)') && isequal(unique(pred.Fold),(1:5)'), ...
        'Incomplete outer folds for %s.',name);
    rows = matched(matched.Dataset==name,:);
    assert(height(rows)==variants && ...
        height(unique(rows(:,{'Fold','Setting','Variant'}),'rows'))==height(rows), ...
        'Incomplete matched fold/setting/variant combinations for %s.',name);
    a = checked_table(out,name+"_splits.csv",observations,["ObservationIndex","Fold"]);
    b = checked_table(out,"improvement/"+name+"_splits.csv",observations,["ObservationIndex","Fold"]);
    assert(isequal(a,b),'Different fixed and matched splits for %s.',name);
end

% Store only relative archive entries. The checkpoint MAT files stay local.
files = ["environment.txt"; "spam_tradeoff.pdf"; "spam_slack.pdf"; ...
    "spam_tradeoff.png"; "spam_slack.png"];
for file=files'
    item=dir(fullfile(out,file));
    assert(isscalar(item) && item.bytes>0,'Missing or empty output %s.',file);
end
for folder = ["","improvement","prediction"]
    listing = dir(fullfile(out,folder,"*.csv"));
    entries = string({listing.name})';
    if strlength(folder)>0, entries=folder+"/"+entries; end
    files = [files;entries]; %#ok<AGROW>
end
archive = fullfile(out,"ARP_results.zip");
temporary = string(tempname(out))+".zip";
try
    zip(temporary,cellstr(files),out);
    [ok,message] = movefile(temporary,archive,'f');
    assert(ok,'Could not finalize the results archive: %s',message);
catch failure
    if isfile(temporary), delete(temporary); end
    rethrow(failure);
end
end

function t = checked_table(out,file,n,cols)
t = readtable(fullfile(out,file),'TextType','string','VariableNamingRule','preserve');
assert(height(t)==n,'Expected %d data rows in %s, found %d.',n,file,height(t));
values = t{:,cellstr(cols)};
assert(all(isfinite(values),'all'),'Nonfinite required metric in %s.',file);
end
