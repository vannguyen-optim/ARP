function fits=compare_real_fits(root,dataset,folds,settings,folder,out)
% One baseline fit is shared by the alternatives for each fold and aspiration.
spam=dataset=="Spambase";
[X,y,group]=load_real_data(root,spam);
if nargin<6, out=fullfile(root,'results'); end
split=outer_split(out,dataset,X,group);
writetable(table((1:numel(split))',split,'VariableNames',{'ObservationIndex','Fold'}),...
    fullfile(folder,dataset+"_splits.csv"));
fits=table;
for fold=folds
    train=split~=fold; test=~train;
    A=X(train,:); m=mean(A); sd=std(A); sd(sd==0)=1;
    U=(A-m)./sd; V=(X(test,:)-m)./sd; b=y(train); c=group(train);
    gt=group(test); target=y(test); p=size(U,2);
    rng(600+fold,'twister'); dense=.03*randn(p,1);
    for setting=settings
        fprintf('Solver comparison, %s fold %d, aspiration %.1f.\n',dataset,fold,setting);
        M=real_model(U,b,c,spam,setting);
        if spam
            initial=[dense;0]; initial=[initial;max(0,1-b.*(M.D*initial))];
        else
            initial=[dense;mean(b(c==1));mean(b(c==2))];
        end
        timer=tic; [x,status,trace]=fit_arp(M,initial);
        solveTime=toc(timer); baselineSteps=trace(end,1);
        timer=tic; [baselineCert,baselineMerit]=evaluate(M,x); baselineTime=solveTime+toc(timer);
        append("ARP1500",x,status,baselineCert,baselineSteps,baselineTime,0);
        timer=tic; improvedCert=refined_certificate(M,x); extra=toc(timer);
        append("Recertify",x,status,improvedCert,baselineSteps,solveTime+extra,extra);
        timer=tic; [z,zstatus,ztrace]=fit_arp_refined(M,x);
        cert=ztrace(end,2); extra=toc(timer);
        append("Polish",z,zstatus,cert,baselineSteps+ztrace(end,1),solveTime+extra,extra);
        if ~spam
            if status=="budget"
                timer=tic; [z,zstatus,ztrace]=fit_arp(M,initial,6000);
                cert=evaluate(M,z); seconds=toc(timer);
                append("ARP6000",z,zstatus,cert,ztrace(end,1),seconds,seconds);
            else
                append("ARP6000",x,status,baselineCert,baselineSteps,baselineTime,0);
            end
        end
        writetable(fits,fullfile(folder,dataset+"_matched.csv"));
    end
end
    function append(variant,point,solverStatus,R,steps,seconds,extra)
        if spam
            prediction=2*(V*point(1:p)+point(p+1)>=0)-1;
            err1=mean(prediction(gt==1)~=target(gt==1));
            err2=mean(prediction(gt==2)~=target(gt==2));
        else
            prediction=V*point(1:p)+point(p+gt);
            err1=sqrt(mean((prediction(gt==1)-target(gt==1)).^2));
            err2=sqrt(mean((prediction(gt==2)-target(gt==2)).^2));
        end
        [legacyCert,merit,slackGap]=evaluate(M,point); viol=max([0;M.A*point-M.b]);
        row=table(dataset,fold,setting,variant,status,solverStatus,R,legacyCert,merit,viol,slackGap, ...
            R<=1e-5 && viol<=1e-8,nnz(point(1:p)),err1,err2,steps,seconds,extra, ...
            R-baselineCert,merit-baselineMerit,norm(point-x), ...
            'VariableNames',{'Dataset','Fold','Setting','Variant','BaselineStatus','Status',...
            'Certificate','OriginalEvaluator','Merit','Violation','ExcessSlack','Certified','Support','Error1','Error2',...
            'Steps','Seconds','ExtraSeconds','DeltaCertificate','DeltaMerit','PointDistance'});
        if isempty(fits), fits=row; else, fits=[fits;row]; end
    end
end

function split=outer_split(out,dataset,X,group)
% Match the original split exactly if available. Avoid splitting duplicate rows.
generated=grouped_fold_ids(X,group,41);
source=fullfile(out,dataset+"_splits.csv");
if ~isfile(source), split=generated; return; end
saved=readtable(source,'VariableNamingRule','preserve');
assert(size(saved,2)==2 && strcmp(saved.Properties.VariableNames{2},'Fold'), ...
    'Invalid split file: %s',source);
index=saved{:,1}; values=saved.Fold;
assert(isnumeric(index) && isequal(sort(index),(1:size(X,1))') && ...
    isnumeric(values) && all(ismember(values,1:5)),'Invalid split rows: %s',source);
split=zeros(size(values)); split(index)=values;
assert(isequal(split,generated), ...
    'Saved folds differ from the original seeded grouped split: %s',source);
end
