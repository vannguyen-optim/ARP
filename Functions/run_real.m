function T=run_real(root,name,out)
name=string(name);
assert(isscalar(name) && any(name==["Spambase","Wine"]), ...
    'Use Spambase or Wine as the dataset name.');
spam=name=="Spambase";
if nargin<3, out=fullfile(root,'results'); end
if ~isfolder(out), mkdir(out); end
[X,y,g]=load_real_data(root,spam); outer=grouped_fold_ids(X,g,41); T=table;
checkpoint=checkpoint_folder(root,out);
writetable(table((1:numel(y))',outer,'VariableNames',{'ObservationIndex','Fold'}),fullfile(out,name+"_splits.csv"));
for fold=1:5
    cache=fullfile(checkpoint,sprintf('%s_f%d.mat',name,fold));
    if isfile(cache)
        prev=load(cache,'rows','traces');
        if isempty(T), T=prev.rows; else, T=[T;prev.rows]; end
        for j=1:numel(prev.traces)
            writematrix(prev.traces(j).data,fullfile(out,prev.traces(j).name));
        end
        writetable(T,fullfile(out,name+"_folds.csv"));
        continue
    end
    traces=struct('name',{},'data',{});
    train=outer~=fold; test=~train; A=X(train,:); B=X(test,:); b=y(train); c=g(train); gt=g(test);
    inner=grouped_fold_ids(A,c,100+fold); m=mean(A); sd=std(A); sd(sd==0)=1;
    U=(A-m)./sd; V=(B-m)./sd; p=size(U,2);
    rng(600+fold,'twister'); dense=.03*randn(p,1);
    for priority=[.2 .5 .8]
        M=real_model(U,b,c,spam,priority);
        if spam
            start=[dense;0]; start=[start;max(0,1-b.*(M.D*start))];
        else
            start=[dense;mean(b(c==1));mean(b(c==2))];
        end
        for method=["ARP","SmoothSQP"]
            timer=tic;
            if method=="ARP"
                [x,status,trace]=fit_arp(M,start); steps=trace(end,1);
                file=sprintf('%s_f%d_r%.1f_trace.csv',name,fold,priority);
                traces(end+1)=struct('name',file,'data',trace);
                writematrix(trace,fullfile(out,file));
            else
                [x,status,steps]=fit_smooth(M,start);
            end
            [cert,merit,excess,bound]=evaluate(M,x); elapsed=toc(timer);
            if spam
                pred=2*((V*x(1:p)+x(p+1))>=0)-1;
            else
                pred=V*x(1:p)+x(p+gt);
            end
            viol=max([0;M.A*x-M.b]); support=nnz(x(1:p));
            appendrow();
        end
    end
    if spam, methods="L1SVM"; costs=[1 2 4]; else, methods=["PooledLasso","SeparateLasso"]; costs=1; end
    for method=methods
        for cost=costs
            timer=tic; [pred,support]=baseline(A,b,c,B,gt,inner,method,cost); elapsed=toc(timer);
            status="validation"; priority=cost; steps=NaN; cert=NaN; merit=NaN; viol=NaN; excess=NaN; bound=NaN;
            appendrow();
        end
    end
    writetable(T,fullfile(out,name+"_folds.csv"));
    rows=T(T.Fold==fold,:); temp=[tempname(checkpoint) '.mat']; save(temp,'rows','traces');
    movefile(temp,cache,'f');
end
if spam
    summary=summarize_folds(T,'SpamMissed','LegitimateBlocked');
    writetable(summary,fullfile(out,'spambase_summary.csv'));
else
    summary=summarize_folds(T,'RedRMSE','WhiteRMSE');
    writetable(summary,fullfile(out,'wine_summary.csv'));
end
    function appendrow()
        target=y(test);
        if spam
            e1=mean(pred(gt==1)~=target(gt==1)); e2=mean(pred(gt==2)~=target(gt==2));
        else
            e1=sqrt(mean((pred(gt==1)-target(gt==1)).^2)); e2=sqrt(mean((pred(gt==2)-target(gt==2)).^2));
        end
        row=table(name,fold,method,priority,e1,e2,support,cert,merit,viol,excess,bound,steps,elapsed,status,...
            'VariableNames',{'Dataset','Fold','Method','Setting','Error1','Error2','Support','Certificate',...
            'Merit','Violation','ExcessSlack','SlackBound','Steps','Seconds','Status'});
        if isempty(T), T=row; else, T=[T;row]; end
    end
end
function result=summarize_folds(data,firstError,secondError)
result = sortrows(unique(data(:,{'Method','Setting'})),{'Method','Setting'});
values = nan(height(result),4);
for i=1:height(result)
    t = data(data.Method==result.Method(i) & data.Setting==result.Setting(i),:);
    assert(height(t)==5 && numel(unique(t.Fold))==5);
    values(i,1:3) = [mean(t.Error1), mean(t.Error2), median(t.Support)];
    if t.Method(1)=="ARP" || t.Method(1)=="SmoothSQP"
        values(i,4) = sum(t.Certificate<=1e-5 & t.Violation<=1e-8);
    end
end
result = [result,array2table(values,'VariableNames', ...
    {firstError,secondError,'MedianSupport','Certified'})];
end
