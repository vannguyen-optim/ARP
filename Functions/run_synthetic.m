function T=run_synthetic(root,out)
if nargin<2, out=fullfile(root,'results'); end
if ~isfolder(out), mkdir(out); end
T=table; C=1.1;
for a=[.1 .4 .7]
    for lambda=[.04 .15 .30]
        b=[1 a]; mid=mean(b); cands=[-2 0 mid 2];
        for j=1:2
            for sg=[-1 1]
                rr=roots([C 0 -sg*(b(j)+.05*sum(b)) C*lambda/2]);
                rr=real(rr(abs(imag(rr))<1e-9 & real(rr)>0)); u=sg*rr.^2;
                interval=[-2 mid 2]; cands=[cands u(u>interval(j)&u<interval(j+1))']; %#ok<AGROW>
            end
        end
        best=min(arrayfun(@(u) merit(b,u,lambda),cands));
        for st=[-1.5 -.25 -.01 .01 .25 1.5]
            for ratio=[.55 .75 1.25]
                arp(b,st,lambda,ratio,0,0,best);
            end
        end
    end
end
for n=[40 80]
    truth=zeros(n,1); truth(1:6)=[1 -1 .8 -.8 .6 -.6];
    for seed=1001:1010
        rng(seed,'twister'); b=truth+randn(n,2).*[.1 .2]; u=.2*randn(n,1);
        for ratio=[.55 .75 1.25], arp(b,u,.04,ratio,seed,truth,NaN); end
        z=[u;max(sum((u-b).^2,1)/2)]; steps=0; flags=[];
        opt=optimoptions('fmincon','Algorithm','sqp','Display','off','MaxIterations',500,...
            'SpecifyObjectiveGradient',true,'SpecifyConstraintGradient',true,'OptimalityTolerance',1e-9);
        for eps0=10.^(-2:-1:-6)
            [z,~,flag,info]=fmincon(@(z) obj(z,b,eps0),z,[],[],[],[],[-2*ones(n,1);-Inf],...
                [2*ones(n,1);Inf],@(z) cons(z,b),opt); steps=steps+info.iterations; flags(end+1)=flag; %#ok<AGROW>
        end
        record(b,z(1:n),.04,NaN,seed,truth,NaN,steps,"SmoothSQP",NaN,strjoin(string(flags),"_"));
    end
end
writetable(T,fullfile(out,'synthetic.csv'));
    function arp(b,x,lam,ratio,seed,truth,best)
        rho=C*ratio; initial=NaN; if isscalar(x), initial=x; end
        for it=0:1000
            if cert(b,x,lam)<=1e-6 || it==1000, break; end
            v=proposal(0);
            if diffh(v)>0
                v=proposal(1);
                if diffh(v)<0
                    lo=0; hi=1;
                    for r=1:48
                        theta=(lo+hi)/2; v=proposal(theta);
                        if diffh(v)>0, lo=theta; else, hi=theta; end
                    end
                end
            end
            assert(merit(b,v,lam)+2*(rho-C/2)*norm(v-x)^2<=merit(b,x,lam)+1e-9);
            x=v;
        end
        if cert(b,x,lam)<=1e-6, status="certified"; else, status="budget"; end
        record(b,x,lam,ratio,seed,truth,best,it,"ARP",initial,status);
        function v=proposal(t)
            g=x-b; active=x~=0; v=zeros(size(x)); h=x-(g(:,2)+t*(g(:,1)-g(:,2))+.05*sum(g,2))/(2*rho);
            v(active)=sign(h(active)).*min(2,max(abs(h(active))-C*lam./(4*rho*sqrt(abs(x(active)))),0));
        end
        function v=diffh(x)
            v=(b(:,2)-b(:,1))'*x+(sum(b(:,1).^2)-sum(b(:,2).^2))/2;
        end
    end
    function record(b,x,lam,ratio,seed,truth,best,it,method,initial,status)
        dimension=numel(x); G=merit(b,x,lam); R=cert(b,x,lam); rmse=NaN; center=NaN;
        if dimension>1, rmse=norm(x-truth)/sqrt(dimension); else, center=b(2); end
        row=table(dimension,center,lam,ratio,seed,initial,method,it,G,R,G-best,nnz(x),rmse,status,...
            'VariableNames',{'Dimension','Center','Lambda','Ratio','Seed','Start','Method','Steps','Merit',...
            'Certificate','GlobalGap','Support','RMSE','Status'});
        if isempty(T), T=row; else, T=[T;row]; end
    end
end
function G=merit(b,x,lam)
h=sum((x-b).^2,1)/2+lam*sum(sqrt(abs(x))); G=max(h)+.05*sum(h);
end
function R=cert(b,x,lam)
% Minimize over simplex weight. Box normals are eliminated coordinatewise.
I=x~=0;
if ~any(I)
    % The unrestricted multiplier on every zero coordinate cancels the
    % weighted gradient. Put all branch weight on an active objective.
    R=0;
    return
end
h=sum((x-b).^2,1)/2; gap=max(h)-h;
g=x(I)-b(I,:)+lam*sign(x(I))./(2*sqrt(abs(x(I))));
e=g(:,2)+.05*sum(g,2); d=g(:,1)-g(:,2); v=x(I);
if any(abs(v)>=2)
    fun=@(t) boxnorm(e+t*d,v)/2+t*gap(1)+(1-t)*gap(2);
    t=fminbnd(fun,0,1); R=sqrt(min([fun(0),fun(t),fun(1)])); return
end
if norm(d)>0, t=min(1,max(0,-(d'*e+gap(1)-gap(2))/(d'*d))); else, t=double(gap(1)<gap(2)); end
R=sqrt(norm(e+t*d)^2/2+t*gap(1)+(1-t)*gap(2));
end
function v=boxnorm(g,x)
g(x>=2)=max(g(x>=2),0); g(x<=-2)=min(g(x<=-2),0); v=sum(g.^2);
end
function [v,g]=obj(z,b,ep)
x=z(1:end-1); q=sum((x-b).^2,1)/2;
v=z(end)+.05*sum(q)+1.1*.04*sum((x.^2+ep^2).^.25);
g=[.05*sum(x-b,2)+1.1*.04*.5*x.*(x.^2+ep^2).^(-.75);1];
end
function [c,ce,G,Ge]=cons(z,b)
x=z(1:end-1); c=sum((x-b).^2,1)'/2-z(end); ce=[]; G=[x-b;-ones(1,2)]; Ge=[];
end
