function [R,G,gap,bound]=evaluate(M,x)
% Feasible evaluated multiplier tuple. Minimize over three branch weights.
[h,B]=parts(M,x); p=M.p; keep=x(1:p)~=0; ix=find(keep);
h(1)=h(1)+sum(sqrt(abs(x(ix))))/M.scale(1);
if ~isempty(ix)
    B(ix,1)=sign(x(ix))./(2*M.scale(1)*sqrt(abs(x(ix))));
end
linear=zeros(3,1); gap=NaN; bound=NaN;
if M.spam
    t=max(0,1-M.y.*(M.D*x(1:p+1))); slack=x(p+2:end);
    gap=norm(slack-t); % mu_l=2 eta_c t_l/N_c, nu_l=0
    for j=1:2
        ids=M.g==j; mu=2*t(ids)/(sum(ids)*M.scale(j+1));
        B(1:p+1,j+1)=-M.D(ids,:)'*(mu.*M.y(ids));
        rows=p+1+find(ids); B(rows,j+1)=B(rows,j+1)-mu;
        linear(j+1)=mu'*max(0,slack(ids)-1+M.y(ids).*(M.D(ids,:)*x(1:p+1)));
    end
end
B=B([ix;(p+1:numel(x))'],:);
cost=max(h)-h+linear;
k=M.k*ones(3,1);
% Test the three closed edges exactly, so inactive weights can be zero even
% when the required certificate tolerance is smaller than a solver tolerance.
vertices=eye(3);
candidates=vertices;
for i=1:2
    for j=i+1:3
        d=B(:,i)-B(:,j);
        curvature=full(d'*d);
        if curvature>0
            slope=full(d'*(B*(k+vertices(:,j))))+(cost(i)-cost(j))/2;
            t=min(1,max(0,-slope/curvature));
            candidates(:,end+1)=t*vertices(:,i)+(1-t)*vertices(:,j);
        end
    end
end
% On the interior eliminate the third weight. A singular quadratic either
% has a boundary minimizer or is constant along a direction to the boundary.
D=B(:,1:2)-B(:,[3 3]); Q=full(D'*D);
if rcond(Q)>eps
    weights=Q\(-full(D'*(B*(k+vertices(:,3))))-(cost(1:2)-cost(3))/2);
    w=[weights;1-sum(weights)];
    if all(w>=0), candidates(:,end+1)=w; end
end
norms=sum((B*(candidates+k)).^2,1);
values=norms+(max(h)-h)'*candidates+linear'*(candidates+k);
R=sqrt(min(values));
G=max(h)+M.k*sum(h);
if M.spam
    alpha=min(2*M.k./([sum(M.g==1);sum(M.g==2)].*M.scale(2:3)));
    bound=(1+sqrt(1+4*alpha))/(2*alpha)*R;
end
end
