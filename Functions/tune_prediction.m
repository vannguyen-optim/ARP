function results = tune_prediction(root,dataset,foldIds,outputRoot)
% Supplementary prediction comparison using the same grouped outer folds as run_real.
% Prediction settings are selected on one grouped inner validation fold.
% Score thresholds affect classification only. Certificate, merit and support refer
% to the fitted, unshifted model. Baselines solve different optimization problems.
% Fold records and complete five-fold summaries are written under prediction/.
dataset = string(validatestring(dataset,{'Spambase','Wine'}));
if nargin < 3, foldIds=1:5; end
validateattributes(foldIds,{'numeric'},{'vector','real','finite','integer','>=',1,'<=',5});
spam = dataset=="Spambase";
[X,y,group] = load_real_data(root,spam);
outer = grouped_fold_ids(X,group,41);
if nargin<4 || isempty(outputRoot)
    cacheDir = checkpoint_folder(root);
    [~,fingerprint] = fileparts(cacheDir);
    out = fullfile(root,'results','prediction',fingerprint);
else
    cacheDir = checkpoint_folder(root,outputRoot);
    out = fullfile(outputRoot,'prediction');
end
if ~isfolder(out), mkdir(out); end
fprintf('Held-out prediction records: %s\n',out);
prefix = "prediction_"+lower(dataset);
results = table;
for fold = unique(foldIds(:))'
    cache = fullfile(cacheDir,sprintf('%s_fold%d.mat',prefix,fold));
    fprintf('Prediction comparison, %s fold %d.\n',dataset,fold);
    if isfile(cache)
        previous = load(cache,'rows');
        rows = previous.rows;
    else
        train = outer~=fold;
        inner = grouped_fold_ids(X(train,:),group(train),100+fold);
        rows = compareFold(X(train,:),y(train),group(train),inner, ...
            X(~train,:),y(~train),group(~train),spam,fold);
        rows.Dataset = repmat(dataset,height(rows),1);
        temp = [tempname(cacheDir) '.mat'];
        save(temp,'rows');
        movefile(temp,cache,'f');
    end
    writetable(rows,fullfile(out,sprintf('%s_fold%d.csv',prefix,fold)));
    if isempty(results), results=rows; else, results=[results;rows]; end %#ok<AGROW>
end

% Publish only a complete five-fold summary from this code/data/runtime version.
allRows = table;
for fold = 1:5
    cache = fullfile(cacheDir,sprintf('%s_fold%d.mat',prefix,fold));
    if ~isfile(cache), return; end
    cached = load(cache,'rows');
    if isempty(allRows), allRows=cached.rows; else, allRows=[allRows;cached.rows]; end %#ok<AGROW>
end
writetable(allRows,fullfile(out,prefix+"_folds.csv"));
summary = unique(allRows(:,{'Dataset','Method','Priority'}),'rows','stable');
summary.MeanGroup1Error = nan(height(summary),1);
summary.MeanGroup2Error = nan(height(summary),1);
summary.MedianSupport = nan(height(summary),1);
for j = 1:height(summary)
    id = allRows.Method==summary.Method(j) & allRows.Priority==summary.Priority(j);
    assert(nnz(id)==5 && numel(unique(allRows.Fold(id)))==5);
    summary.MeanGroup1Error(j) = mean(allRows.Group1Error(id));
    summary.MeanGroup2Error(j) = mean(allRows.Group2Error(id));
    summary.MedianSupport(j) = median(allRows.Support(id));
end
writetable(summary,fullfile(out,prefix+"_summary.csv"));
end

function rows = compareFold(A,b,group,inner,B,bTest,gTest,spam,fold)
% Spambase uses the baseline cost scenarios. Wine minimizes the sum of the
% two group MSEs on validation and reports the two test RMSEs separately.
priorities = 1;
if spam, priorities = [1 2 4]; end
scaleFactors = [1 8]; % multiply sqrt(number of predictors); larger means weaker sparsity
aspirations = [.2 .5 .8];
nCosts = numel(priorities);
best = inf(1,nCosts);
choice = zeros(nCosts,2);
threshold = zeros(1,nCosts);
fit = inner~=1;
val = ~fit;
[U,V] = standardize(A(fit,:),A(val,:));
rng(600+fold,'twister');
dense = .03*randn(size(A,2),1);
for factor = scaleFactors
    for aspiration = aspirations
        [scores,~,~,~,~,~] = trainARP(U,b(fit),group(fit),V,group(val), ...
            spam,dense,factor,aspiration);
        for k = 1:nCosts
            if spam
                % Same threshold grid and weighted loss as the L1-SVM baseline.
                q = quantile(scores,0:.05:1);
                cuts = unique([0;q(:)]);
                loss = arrayfun(@(cut) mean(scores(group(val)==1)<cut) + ...
                    priorities(k)*mean(scores(group(val)==2)>=cut),cuts);
                [metric,at] = min(loss);
                t = cuts(at);
            else
                residual = scores-b(val);
                metric = mean(residual(group(val)==1).^2)+mean(residual(group(val)==2).^2);
                t = 0;
            end
            if metric<best(k)
                best(k)=metric; choice(k,:)=[factor aspiration]; threshold(k)=t;
            end
        end
    end
end
assert(all(isfinite(best)),'No finite ARP validation score.');
% Refit using outer training data only. Different cost scenarios may select
% the same model and differ only in their validation-selected threshold.
[U,V] = standardize(A,B);
uniqueModels = unique(choice,'rows','stable');
rows = table;
for j = 1:size(uniqueModels,1)
    factor = uniqueModels(j,1); aspiration = uniqueModels(j,2);
    [scores,support,certificate,merit,status,violation] = trainARP( ...
        U,b,group,V,gTest,spam,dense,factor,aspiration);
    for k = find(all(choice==uniqueModels(j,:),2))'
        prediction = scores;
        if spam, prediction = 2*(scores>=threshold(k))-1; end
        row = resultRow(fold,"TunedARP",priorities(k),factor,aspiration,threshold(k), ...
            best(k),prediction,bTest,gTest,spam,support,certificate,merit,status,violation);
        if isempty(rows), rows=row; else, rows=[rows;row]; end %#ok<AGROW>
    end
end
if spam, methods="L1SVM"; else, methods=["PooledLasso","SeparateLasso"]; end
for method = methods
    for priority = priorities
        [prediction,support] = baseline(A,b,group,B,gTest,inner,method,priority);
        row = resultRow(fold,method,priority,NaN,NaN,NaN,NaN,prediction, ...
            bTest,gTest,spam,support,NaN,NaN,"validation",NaN);
        if isempty(rows), rows=row; else, rows=[rows;row]; end %#ok<AGROW>
    end
end
end

function [pred,support,certificate,merit,status,violation] = trainARP(X,y,g,T,gt,spam,dense,factor,aspiration)
M = real_model(X,y,g,spam,aspiration);
M.scale(1) = M.scale(1)*factor; % sparsity term has zero smooth curvature
if spam
    u = [dense;0]; start = [u;max(0,1-y.*(M.D*u))];
else
    start = [dense;mean(y(g==1));mean(y(g==2))];
end
[x,status] = fit_arp(M,start);
support = nnz(x(1:M.p));
[certificate,merit] = evaluate(M,x);
violation = max([0;M.A*x-M.b]);
if spam, pred=T*x(1:M.p)+x(M.p+1); else, pred=T*x(1:M.p)+x(M.p+gt); end
end

function row = resultRow(fold,method,priority,factor,asp,threshold,loss,pred,y,g, ...
    spam,support,certificate,merit,status,violation)
if spam
    a=mean(pred(g==1)~=y(g==1)); b=mean(pred(g==2)~=y(g==2));
else
    a=sqrt(mean((pred(g==1)-y(g==1)).^2)); b=sqrt(mean((pred(g==2)-y(g==2)).^2));
end
row=table(fold,method,priority,factor,asp,threshold,loss,a,b,support,certificate,merit,status,violation, ...
    'VariableNames',{'Fold','Method','Priority','ScaleFactor','Aspiration','Threshold','ValidationLoss', ...
    'Group1Error','Group2Error','Support','TrainingCertificate','TrainingMerit','Status','Violation'});
end

function [U,V]=standardize(X,Y)
mu=mean(X,1); s=std(X,0,1); s(s==0)=1; U=(X-mu)./s; V=(Y-mu)./s;
end
