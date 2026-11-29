function M=real_model(X,y,g,spam,priority)
% Coefficients, intercept(s), then lifted slacks for classification.
M.X=X; M.y=y; M.g=g; M.spam=spam; M.p=size(X,2); M.k=.05;
n=numel(y); p=M.p;
if spam
    M.D=sparse([X ones(n,1)]);
    M.A=[-spdiags(y,0,n,n)*M.D,-speye(n);sparse(n,p+1),-speye(n)];
    M.b=[-ones(n,1);zeros(n,1)]; M.scale=[sqrt(p);1;1];
    L=[0;2/sum(g==1);2/sum(g==2)];
else
    M.D=sparse([X double(g==1) double(g==2)]);
    M.A=sparse(0,p+2); M.b=zeros(0,1);
    M.scale=[sqrt(p);1;1]; L=zeros(3,1);
    for j=1:2
        D=M.D(g==j,:); v=y(g==j);
        M.scale(j+1)=max(mean((v-mean(v)).^2)/2,1e-6);
        L(j+1)=norm(full(D),2)^2/(numel(v)*M.scale(j+1));
    end
end
M.r=[0;.5;priority]; % aspirations in normalized objective units
M.rho=.75*(max(L)+M.k*sum(L));
end
