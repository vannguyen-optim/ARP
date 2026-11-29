function [R,G,gap,bound]=refined_certificate(M,x)
% Evaluate the original lifted certificate at the supplied feasible point.
% Preserve the existing upper bound, then improve its multiplier tuple.
% No coefficient, intercept, or slack in x changes.
[R,G,gap,bound]=evaluate(M,x);
if ~M.spam || R==0, return; end
p=M.p; k=M.k*ones(3,1); h=-M.r; slack=x(p+2:end);
index=find(x(1:p)~=0);
% Free zero-coordinate multipliers cancel the omitted feature components.
design=spdiags(M.y,0,numel(M.y),numel(M.y))*M.D(:,[index;p+1]);
penalty=[sign(x(index))./(2*M.scale(1)*sqrt(abs(x(index))));0];
h(1)=h(1)+sum(sqrt(abs(x(index))))/M.scale(1);
margin=1-M.y.*(M.D*x(1:p+1)); t=max(0,margin);
hingeSlack=max(slack-margin,0); lowerSlack=max(slack,0);
n=numel(slack);
L=sparse(n,3); initialMu=sparse(n,3);
for c=1:2
    mask=M.g==c; scale=sum(mask)*M.scale(c+1);
    h(c+1)=h(c+1)+sum(slack(mask).^2)/scale;
    L(mask,c+1)=2*slack(mask)/scale;
    initialMu(mask,c+1)=2*t(mask)/scale;
end
branch=max(h)-h;
P=[penalty,sparse(numel(penalty),2)];
base=P-design'*initialMu;
w=best_simplex([base;L-initialMu],zeros(size(base,1)+n,1),k,branch+initialMu'*hingeSlack);
mu=full(initialMu*(w+k)); nu=zeros(n,1); B=[P;L];
best=R^2;
for pass=1:6
    target=P*(w+k);
    rhs=L*(w+k);
    % With nu fixed, eliminating the positivity-constrained hinge multipliers
    % gives a strongly convex dual in at most q+1 variables.
    mu=hinge_block(design,target,rhs-nu-hingeSlack/2,mu);
    nu=max(rhs-mu-lowerSlack/2,0);
    offset=[-design'*mu;-mu-nu];
    w=best_simplex(B,offset,k,branch);
    value=norm(B*(w+k)+offset)^2+branch'*w+hingeSlack'*mu+lowerSlack'*nu;
    if ~isfinite(value) || value>=best, break; end
    decrease=best-value; best=value;
    if best<=1e-12 || decrease<=1e-6*max(best,realmin), break; end
end
R=sqrt(best);
alpha=min(2*M.k./([sum(M.g==1);sum(M.g==2)].*M.scale(2:3)));
bound=(1+sqrt(1+4*alpha))/(2*alpha)*R;
end

function result=hinge_block(D,a,v,start)
% Minimize ||a-D'*mu||^2+||mu-v||^2 over mu>=0.
r=full(a-D'*start); result=start;
best=norm(r)^2+norm(start-v)^2; eyeD=speye(numel(r));
for it=1:22
    mu=max(0,v+D*r);
    adj=D'*mu;
    primal=norm(a-adj)^2+norm(mu-v)^2;
    if primal<best, result=mu; best=primal; end
    grad=r-a+adj;
    if norm(grad)<=1e-11*(1+norm(a)), break; end
    active=D(mu>0,:); step=(eyeD+active'*active)\grad;
    slope=full(grad'*step);
    current=norm(r-a)^2/2+norm(mu)^2/2;
    length=1; accepted=false;
    for search=1:24
        next=r-length*step;
        test=norm(next-a)^2/2+norm(max(0,v+D*next))^2/2;
        if test<=current-1e-4*length*slope, accepted=true; break; end
        length=length/2;
    end
    if ~accepted, break; end
    r=next;
end
end

function w=best_simplex(B,offset,k,cost)
% Enumerate vertices, closed edges, and the two-dimensional interior.
V=eye(3); candidates=V; base=B*k+offset;
for i=1:2
    for j=i+1:3
        d=B(:,i)-B(:,j); q=full(d'*d);
        if q>0
            t=min(1,max(0,-(full(d'*(base+B(:,j)))+(cost(i)-cost(j))/2)/q));
            candidates(:,end+1)=t*V(:,i)+(1-t)*V(:,j);
        end
    end
end
D=B(:,1:2)-B(:,[3 3]); Q=full(D'*D);
if rcond(Q)>eps
    t=Q\(-full(D'*(base+B(:,3)))-(cost(1:2)-cost(3))/2);
    candidate=[t;1-sum(t)];
    if all(candidate>=0), candidates(:,end+1)=candidate; end
end
values=sum((B*candidates+base).^2,1)+cost'*candidates;
[~,i]=min(values); w=candidates(:,i);
end
