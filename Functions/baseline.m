function [pred,support]=baseline(X,y,g,T,gtest,inner,method,cost)
% Select penalties and decision threshold using a fixed inner validation fold.
fit=inner~=1; val=~fit; grid=[.001 .01 .1]; best=Inf;
for lam=grid
    [score,~]=trainpredict(X(fit,:),y(fit),g(fit),X(val,:),g(val),lam);
    if method=="L1SVM"
        qq=quantile(score,0:.05:1); thresholds=unique([0;qq(:)]);
        for t=thresholds'
            loss=mean(score(g(val)==2)>=t)*cost+mean(score(g(val)==1)<t);
            if loss<best, best=loss; chosen=lam; cut=t; end
        end
    else
        loss=mean((score(g(val)==1)-y(val & g==1)).^2)+mean((score(g(val)==2)-y(val & g==2)).^2);
        if loss<best, best=loss; chosen=lam; cut=0; end
    end
end
[pred,support]=trainpredict(X,y,g,T,gtest,chosen);
if method=="L1SVM", pred=2*(pred>=cut)-1; end
    function [score,nn]=trainpredict(A,b,c,B,ct,lambda)
        m=mean(A); sd=std(A); sd(sd==0)=1; A=(A-m)./sd; B=(B-m)./sd;
        if method=="L1SVM"
            % fitclinear normalizes each class to its prior mass. Class -1 is legitimate.
            prior=[cost,1]/(cost+1);
            mdl=fitclinear(A,b,'Learner','svm','Regularization','lasso','Lambda',lambda,...
                'Solver','sparsa','Prior',prior,'ClassNames',[-1;1]);
            score=B*mdl.Beta+mdl.Bias; nn=nnz(mdl.Beta);
        elseif method=="PooledLasso"
            Ac=A; bc=b; shift=zeros(2,1); centers=zeros(2,size(A,2));
            for j=1:2
                id=c==j; centers(j,:)=mean(A(id,:)); shift(j)=mean(b(id));
                Ac(id,:)=A(id,:)-centers(j,:); bc(id)=b(id)-shift(j);
            end
            coef=lasso(Ac,bc,'Lambda',lambda,'Standardize',false);
            score=(B-centers(ct,:))*coef+shift(ct); nn=nnz(coef);
        else
            score=zeros(size(ct)); used=false(size(A,2),1);
            for j=1:2
                id=c==j; [coef,info]=lasso(A(id,:),b(id),'Lambda',lambda,'Standardize',false);
                score(ct==j)=B(ct==j,:)*coef+info.Intercept; used=used|coef~=0;
            end
            nn=nnz(used);
        end
    end
end
